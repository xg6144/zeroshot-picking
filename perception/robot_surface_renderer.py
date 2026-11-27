"""Fast URDF + STL Visible Robot Mesh Surface Depth Renderer for Metric Anchoring.

Eliminates the systematic 3-6 cm link-radius bias of joint-center depth anchoring by
sampling dense exterior surface points + outward unit normals from the exact robot STL
meshes, transforming them via URDF forward kinematics, and performing backface-culled
Z-buffer occlusion culling in ~2-4 ms on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from perception.fr3_kinematics import FR3DH145Kinematics, _make_tf, _rpy_to_matrix


# Solid body links used for dense surface metric depth anchoring (excludes thin 4-bar linkage bars)
SOLID_SURFACE_LINKS: Tuple[str, ...] = (
    "base_link",
    "shoulder_link",
    "upperarm_link",
    "forearm_link",
    "wrist1_link",
    "wrist2_link",
    "wrist3_link",
    "gripper_base_link",
)

# All visual links (used when rendering full robot occlusion mask to protect tabletop anchors)
ALL_VISUAL_MASK_LINKS: Tuple[str, ...] = SOLID_SURFACE_LINKS + (
    "finger1_knuckle_link",
    "finger1_finger_link",
    "finger1_inner_knuckle_link",
    "finger1_finger_tip_link",
    "finger2_knuckle_link",
    "finger2_finger_link",
    "finger2_inner_knuckle_link",
    "finger2_finger_tip_link",
)


@dataclass
class LinkSurfaceCloud:
    link_name: str
    points_local: np.ndarray   # (N, 3) float64 in link frame (meters)
    normals_local: np.ndarray  # (N, 3) float64 unit outward normals in link frame
    is_solid_anchor: bool


@dataclass
class RenderedRobotSurface:
    anchor_pts_base: np.ndarray   # (M, 3) visible, front-facing, interior robot surface points in base_link
    anchor_uv: np.ndarray         # (M, 2) projected pixel coordinates (u, v)
    anchor_z_cam: np.ndarray      # (M,) rendered camera-frame surface depth (meters)
    robot_mask: np.ndarray        # (H, W) uint8 binary silhouette mask of full robot (1=robot, 0=bg)
    depth_buffer: np.ndarray      # (H_buf, W_buf) float32 rendered surface Z-buffer (0 = empty)


def _load_binary_stl_triangles(stl_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load binary STL into (v1, v2, v3) triangle vertex arrays of shape (T, 3)."""
    data = stl_path.read_bytes()
    n_tris = struct.unpack("<I", data[80:84])[0]
    dtype = np.dtype([
        ("normal", "<3f4"),
        ("v1", "<3f4"),
        ("v2", "<3f4"),
        ("v3", "<3f4"),
        ("attr", "<u2"),
    ])
    arr = np.frombuffer(data[84 : 84 + n_tris * 50], dtype=dtype)
    return (
        arr["v1"].astype(np.float64),
        arr["v2"].astype(np.float64),
        arr["v3"].astype(np.float64),
    )


def _sample_surface_points_and_normals(
    stl_path: Path,
    n_samples: int,
    visual_tf: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly area-sample points + outward unit normals on a binary STL mesh."""
    v1, v2, v3 = _load_binary_stl_triangles(stl_path)
    e1 = v2 - v1
    e2 = v3 - v1
    cross = np.cross(e1, e2)
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1e-12
    v1, v2, v3, cross, double_area = v1[valid], v2[valid], v3[valid], cross[valid], double_area[valid]

    probs = double_area / np.sum(double_area)
    tri_idx = rng.choice(len(v1), size=n_samples, replace=True, p=probs)

    # Uniform barycentric sampling inside each chosen triangle
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1.0 - r1) * v1[tri_idx] + (r1 * (1.0 - r2)) * v2[tri_idx] + (r1 * r2) * v3[tri_idx]

    norms = cross[tri_idx] / (double_area[tri_idx, None] + 1e-12)

    # Apply URDF visual <origin> transform
    R_v = visual_tf[:3, :3]
    t_v = visual_tf[:3, 3]
    pts_link = (R_v @ pts.T).T + t_v.reshape(1, 3)
    norms_link = (R_v @ norms.T).T
    norms_link /= np.linalg.norm(norms_link, axis=1, keepdims=True) + 1e-12
    return pts_link, norms_link


class RobotSurfaceRenderer:
    """Fast CPU Z-buffer surface renderer built directly from URDF + STL meshes."""

    def __init__(
        self,
        kinematics: Optional[FR3DH145Kinematics] = None,
        urdf_path: Optional[Path | str] = None,
        points_per_solid_link: int = 2000,
        points_per_finger_link: int = 350,
        seed: int = 42,
    ) -> None:
        self.kin = kinematics if kinematics is not None else FR3DH145Kinematics(urdf_path)
        self.urdf_path = self.kin.urdf_path
        self.urdf_dir = self.urdf_path.parent
        self.clouds: List[LinkSurfaceCloud] = []
        self._load_urdf_meshes(points_per_solid_link, points_per_finger_link, seed)

    def _load_urdf_meshes(self, n_solid: int, n_finger: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()

        for link_elem in root.findall("link"):
            lname = link_elem.attrib.get("name", "")
            if lname not in ALL_VISUAL_MASK_LINKS:
                continue
            vis = link_elem.find("visual")
            if vis is None:
                continue
            mesh_elem = vis.find("geometry/mesh")
            if mesh_elem is None:
                continue
            fname = mesh_elem.attrib.get("filename", "")
            stl_path = (self.urdf_dir / fname).resolve()
            if not stl_path.exists():
                continue

            orig_elem = vis.find("origin")
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if orig_elem is not None:
                if "xyz" in orig_elem.attrib:
                    xyz = [float(v) for v in orig_elem.attrib["xyz"].split()]
                if "rpy" in orig_elem.attrib:
                    rpy = [float(v) for v in orig_elem.attrib["rpy"].split()]
            vis_tf = _make_tf(_rpy_to_matrix(rpy), np.array(xyz, dtype=np.float64))

            is_solid = lname in SOLID_SURFACE_LINKS
            n_pts = n_solid if is_solid else n_finger
            pts, norms = _sample_surface_points_and_normals(stl_path, n_pts, vis_tf, rng)
            self.clouds.append(
                LinkSurfaceCloud(
                    link_name=lname,
                    points_local=pts,
                    normals_local=norms,
                    is_solid_anchor=is_solid,
                )
            )

    def get_posed_surface_base(
        self, joint_map: Dict[str, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform all sampled STL surface points & normals to base_link for joint_map.

        Returns:
            pts_base (N, 3), norms_base (N, 3), is_solid (N,) bool
        """
        tfs = self.kin.forward_kinematics(joint_map)
        pts_list, norms_list, solid_list = [], [], []
        for c in self.clouds:
            if c.link_name not in tfs:
                continue
            T = tfs[c.link_name]
            R, t = T[:3, :3], T[:3, 3]
            pts_list.append((R @ c.points_local.T).T + t.reshape(1, 3))
            norms_list.append((R @ c.normals_local.T).T)
            solid_list.append(np.full(len(c.points_local), c.is_solid_anchor, dtype=bool))
        if not pts_list:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,), dtype=bool)
        return (
            np.vstack(pts_list),
            np.vstack(norms_list),
            np.concatenate(solid_list),
        )

    def render_visible_surface(
        self,
        joint_map: Dict[str, float],
        R_cam_base: np.ndarray,
        t_cam_base: np.ndarray,
        focal_px: float,
        width: int,
        height: int,
        max_anchors: int = 320,
        zbuf_stride: int = 4,
        interior_erode_px: int = 6,
        min_facing_cos: float = 0.25,
        posed_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> RenderedRobotSurface:
        """Render backface-culled, Z-buffered visible robot surface anchors & silhouette mask.

        Args:
            joint_map: Robot joint angles.
            R_cam_base, t_cam_base, focal_px: Current camera pose & focal length.
            width, height: Full image resolution.
            max_anchors: Max uniformly subsampled interior robot surface anchors returned.
            zbuf_stride: Spatial bin size (px) for fast Z-buffer occlusion culling.
            interior_erode_px: Erode robot silhouette by this many pixels to avoid DepthPro2 boundary bleed.
            min_facing_cos: Minimum dot(-normal_cam, view_dir) to reject grazing link edges.
            posed_cache: Optional precomputed (pts_base, norms_base, is_solid) for same joint_map.
        """
        if posed_cache is None:
            pts_base, norms_base, is_solid = self.get_posed_surface_base(joint_map)
        else:
            pts_base, norms_base, is_solid = posed_cache

        bw = max(16, width // zbuf_stride)
        bh = max(16, height // zbuf_stride)
        zbuf = np.full((bh, bw), np.inf, dtype=np.float64)
        mask_small = np.zeros((bh, bw), dtype=np.uint8)

        if len(pts_base) == 0:
            return RenderedRobotSurface(
                anchor_pts_base=np.zeros((0, 3)),
                anchor_uv=np.zeros((0, 2)),
                anchor_z_cam=np.zeros((0,)),
                robot_mask=np.zeros((height, width), dtype=np.uint8),
                depth_buffer=np.zeros((bh, bw), dtype=np.float32),
            )

        R = np.asarray(R_cam_base, dtype=np.float64)
        t = np.asarray(t_cam_base, dtype=np.float64).reshape(1, 3)

        pts_cam = (R @ pts_base.T).T + t
        z_cam = pts_cam[:, 2]
        in_front = z_cam > 0.12

        cx, cy = 0.5 * width, 0.5 * height
        u = np.where(in_front, focal_px * (pts_cam[:, 0] / np.where(in_front, z_cam, 1.0)) + cx, -1.0)
        v = np.where(in_front, focal_px * (pts_cam[:, 1] / np.where(in_front, z_cam, 1.0)) + cy, -1.0)

        in_img = in_front & (u >= 0.0) & (u < width - 1.0) & (v >= 0.0) & (v < height - 1.0)
        idx_img = np.where(in_img)[0]
        if len(idx_img) == 0:
            return RenderedRobotSurface(
                anchor_pts_base=np.zeros((0, 3)),
                anchor_uv=np.zeros((0, 2)),
                anchor_z_cam=np.zeros((0,)),
                robot_mask=np.zeros((height, width), dtype=np.uint8),
                depth_buffer=np.zeros((bh, bw), dtype=np.float32),
            )

        bx = np.clip((u[idx_img] / zbuf_stride).astype(np.int32), 0, bw - 1)
        by = np.clip((v[idx_img] / zbuf_stride).astype(np.int32), 0, bh - 1)
        z_img = z_cam[idx_img]

        # Fast vectorized Z-buffer occlusion check across all visual links (including fingers)
        np.minimum.at(zbuf, (by, bx), z_img)
        mask_small[by, bx] = 1

        # Close tiny point gaps and upsample silhouette mask to full resolution
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, k_close)
        robot_mask = cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_NEAREST)

        # Interior mask eroded away from silhouette edges (eliminates monocular edge-bleed)
        if interior_erode_px > 0:
            k_er = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * interior_erode_px + 1, 2 * interior_erode_px + 1)
            )
            interior_mask = cv2.erode(robot_mask, k_er)
        else:
            interior_mask = robot_mask

        # Filter to visible (frontmost Z-buffer), solid-body, front-facing, interior surface points
        z_cell_min = zbuf[by, bx]
        visible = z_img <= (z_cell_min + 0.015)

        norms_cam = (R @ norms_base[idx_img].T).T
        # View vector from surface point to camera origin is -pts_cam
        view_vec = -pts_cam[idx_img]
        view_dist = np.linalg.norm(view_vec, axis=1) + 1e-12
        facing_cos = np.sum(norms_cam * view_vec, axis=1) / view_dist

        ui = np.clip(np.round(u[idx_img]).astype(np.int32), 0, width - 1)
        vi = np.clip(np.round(v[idx_img]).astype(np.int32), 0, height - 1)
        is_interior = interior_mask[vi, ui] > 0

        keep = visible & is_solid[idx_img] & (facing_cos >= min_facing_cos) & is_interior
        sel_idx = idx_img[keep]

        # Keep at most 1 closest point per Z-buffer bin so anchors are spatially uniform across the arm
        if len(sel_idx) > 0:
            sel_bx = bx[keep]
            sel_by = by[keep]
            sel_z = z_cam[sel_idx]
            order = np.argsort(sel_z)
            sel_idx = sel_idx[order]
            sel_keys = sel_by[order] * bw + sel_bx[order]
            _, uniq_pos = np.unique(sel_keys, return_index=True)
            sel_idx = sel_idx[uniq_pos]

            if len(sel_idx) > max_anchors:
                step = np.linspace(0, len(sel_idx) - 1, max_anchors, dtype=np.int32)
                sel_idx = sel_idx[step]

        depth_buf_out = np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)
        return RenderedRobotSurface(
            anchor_pts_base=pts_base[sel_idx].copy(),
            anchor_uv=np.column_stack([u[sel_idx], v[sel_idx]]),
            anchor_z_cam=z_cam[sel_idx].copy(),
            robot_mask=robot_mask,
            depth_buffer=depth_buf_out,
        )
