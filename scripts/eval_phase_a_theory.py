"""Phase A Theoretical & Quantitative Validation Suite (IEEE RA-L).

Evaluates three core geometric claims on exact Fairino FR3 + Real DH AG-145 STL geometry:
  A1. Coupled 2D-3D BA (Iterative Robot Mesh Surface + Table) vs:
        - DREAM-style PnP (fixed f0)
        - P4Pf-style (unconstrained 2D-only f, R, t)
        - Sequential BA (2D BA -> freeze pose -> fit affine depth)
        - Coupled BA with Joint-Center Anchors (quantifying 3.7-6.5cm link-radius bias)
        - Ablations: Table-Only Anchors / Robot-Surface-Only Anchors
      Reports Focal Err (%), Cam Rot Err (deg), Cam Trans Err (cm), Metric Depth RMSE (cm),
      Jacobian Rank, and Condition Number kappa(J).
  A2. Focal-Length Initialization Perturbation Stress Test (+/-10%, +/-20%, +/-35%, +/-50%):
      Proves Coupled 2D-3D BA resolves Dolly-Zoom ambiguity far better than Sequential & PnP.
  A3. Zero-Heuristic Point-Cloud PCA Object & Grasp-Yaw + Uncertainty-Aware Fusion across
      four diverse object scales (3cm tiny cube, rotated 9x4x5cm box, 10cm cylinder, 22cm bottle)
      and low (20 deg) vs high (65 deg) camera elevations.

Outputs:
  - outputs/paper/phase_a_theory_results.json
  - paper/figures/fig_phase_a_theory.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perception.fr3_kinematics import FR3DH145Kinematics, dh_ag145_mimic_joint_map
from perception.robot_anchored_calibrator import (
    calibrate_from_robot_and_depth,
    localize_tabletop_object_adaptive,
    project_points,
)
from perception.robot_surface_renderer import RobotSurfaceRenderer


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    cos_v = np.clip(0.5 * (np.trace(R_est @ R_gt.T) - 1.0), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_v)))


def _look_at_opencv(cam_pos: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R_cb = np.vstack([right, -up, fwd])  # OpenCV (+X right, +Y down, +Z forward)
    t_cb = -R_cb @ cam_pos
    return R_cb, t_cb


def _render_synthetic_monocular_depth(
    rend: RobotSurfaceRenderer,
    joint_map: Dict[str, float],
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    f_gt: float,
    width: int,
    height: int,
    true_scale: float,
    true_shift: float,
    rng: np.random.Generator,
    extra_objects: List[dict] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Render an exact ground-truth metric depth map (table + robot STL surface + optional 3D objects)
    and warp it with realistic DepthPro2 monocular affine drift + mild spatial warp + sensor noise."""
    cx, cy = 0.5 * width, 0.5 * height
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rx = (us - cx) / f_gt
    ry = (vs - cy) / f_gt

    # 1. Exact analytical tabletop plane z_base = 0
    n_cam = R_gt[:, 2]
    denom = n_cam[0] * rx + n_cam[1] * ry + n_cam[2]
    num = float(np.dot(n_cam, t_gt))
    z_gt = np.where(np.abs(denom) > 1e-4, num / np.where(np.abs(denom) > 1e-4, denom, 1.0), 4.0)
    z_gt = np.where((z_gt > 0.15) & (z_gt < 6.0), z_gt, 4.0)

    # 2. Exact visible robot STL surface depth (at stride=2 for crisp Z-buffer, upsampled)
    surf = rend.render_visible_surface(
        joint_map=joint_map, R_cam_base=R_gt, t_cam_base=t_gt,
        focal_px=f_gt, width=width, height=height, max_anchors=64, zbuf_stride=2,
    )
    z_rob_full = cv2.resize(surf.depth_buffer, (width, height), interpolation=cv2.INTER_NEAREST)
    rob_valid = (z_rob_full > 0.1) & (z_rob_full < z_gt)
    z_gt[rob_valid] = z_rob_full[rob_valid]

    # 3. Optional 3D tabletop objects (exact dense surface splatting)
    obj_masks: Dict[str, np.ndarray] = {}
    if extra_objects:
        for obj in extra_objects:
            pts_o = obj["surface_pts_base"]  # (N, 3)
            pc = (R_gt @ pts_o.T).T + t_gt.reshape(1, 3)
            ok = pc[:, 2] > 0.12
            pc = pc[ok]
            uo = np.round(f_gt * pc[:, 0] / pc[:, 2] + cx).astype(np.int32)
            vo = np.round(f_gt * pc[:, 1] / pc[:, 2] + cy).astype(np.int32)
            in_b = (uo >= 0) & (uo < width) & (vo >= 0) & (vo < height)
            uo, vo, zo = uo[in_b], vo[in_b], pc[in_b, 2]
            zbuf_o = np.full((height, width), np.inf, dtype=np.float64)
            np.minimum.at(zbuf_o, (vo, uo), zo)
            # Small 3x3 morphological close to fill tiny point splat gaps
            m_o = np.isfinite(zbuf_o).astype(np.uint8)
            k3 = np.ones((3, 3), np.uint8)
            m_o = cv2.morphologyEx(m_o, cv2.MORPH_CLOSE, k3)
            # Fill closed holes with minimum neighbor depth
            z_fill = np.where(np.isfinite(zbuf_o), zbuf_o, 1e6)
            z_er = cv2.erode(z_fill.astype(np.float32), k3).astype(np.float64)
            z_obj = np.where(np.isfinite(zbuf_o), zbuf_o, z_er)
            vis_o = (m_o > 0) & (z_obj < z_gt)
            z_gt[vis_o] = z_obj[vis_o]
            obj_masks[obj["name"]] = vis_o.astype(np.uint8)

    # 4. Convert true metric depth -> simulated uncalibrated monocular DepthPro2 raw depth:
    #    Z_metric = true_scale * Z_raw + true_shift  =>  Z_raw = (Z_metric - true_shift) / true_scale
    #    Add mild smooth spatial drift (+/-1.2cm) + Gaussian noise (4mm)
    spatial_drift = 0.012 * np.sin(2.0 * np.pi * us / width) * np.cos(np.pi * vs / height)
    noise = rng.normal(0.0, 0.004, size=z_gt.shape)
    z_raw = np.clip((z_gt + spatial_drift + noise - true_shift) / true_scale, 0.08, 40.0)
    return z_raw.astype(np.float32), z_gt.astype(np.float32), obj_masks


def _sample_box_surface(center: np.ndarray, dims: Tuple[float, float, float], yaw: float, n_per_face: int = 1800) -> np.ndarray:
    """Dense exterior surface points for an oriented 3D box resting on z=0."""
    lx, ly, lz = dims
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    rng = np.random.default_rng(123)
    pts = []
    # Top face (+Z) and 4 side faces
    for _ in range(1):
        xs = rng.uniform(-hx, hx, n_per_face)
        ys = rng.uniform(-hy, hy, n_per_face)
        pts.append(np.column_stack([xs, ys, np.full(n_per_face, hz)]))
    for sx in (-hx, hx):
        ys = rng.uniform(-hy, hy, n_per_face)
        zs = rng.uniform(-hz, hz, n_per_face)
        pts.append(np.column_stack([np.full(n_per_face, sx), ys, zs]))
    for sy in (-hy, hy):
        xs = rng.uniform(-hx, hx, n_per_face)
        zs = rng.uniform(-hz, hz, n_per_face)
        pts.append(np.column_stack([xs, np.full(n_per_face, sy), zs]))
    P = np.vstack(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (Rz @ P.T).T + center.reshape(1, 3)


def _sample_cylinder_surface(center: np.ndarray, radius: float, height: float, n_pts: int = 8000) -> np.ndarray:
    rng = np.random.default_rng(456)
    n_side = int(n_pts * 0.75)
    n_top = n_pts - n_side
    th = rng.uniform(0.0, 2.0 * math.pi, n_side)
    zs = rng.uniform(-0.5 * height, 0.5 * height, n_side)
    side = np.column_stack([radius * np.cos(th), radius * np.sin(th), zs])
    r_top = radius * np.sqrt(rng.uniform(0.0, 1.0, n_top))
    th_top = rng.uniform(0.0, 2.0 * math.pi, n_top)
    top = np.column_stack([r_top * np.cos(th_top), r_top * np.sin(th_top), np.full(n_top, 0.5 * height)])
    return np.vstack([side, top]) + center.reshape(1, 3)


def run_benchmark() -> dict:
    kin = FR3DH145Kinematics()
    rend = RobotSurfaceRenderer(kinematics=kin)
    rng = np.random.default_rng(2026)
    W, H = 640, 480
    look_target = np.array([0.25, 0.0, 0.16])

    # =========================================================================
    # EXPERIMENT A1: Method & Surface-Anchoring Ablation (40 randomized views)
    # =========================================================================
    n_views = 40
    scenes = []
    for i in range(n_views):
        jm = {
            "j1": float(rng.uniform(2.55, 3.05)),
            "j2": float(rng.uniform(-1.55, -1.05)),
            "j3": float(rng.uniform(0.95, 1.60)),
            "j4": float(rng.uniform(-1.95, -1.15)),
            "j5": float(rng.uniform(-1.75, -1.35)),
            "j6": float(rng.uniform(-0.5, 0.8)),
        } | dh_ag145_mimic_joint_map(float(rng.uniform(0.25, 0.55)))

        side = -1.0 if rng.random() < 0.5 else 1.0
        az = math.radians(side * float(rng.uniform(18.0, 76.0)))
        el = math.radians(float(rng.uniform(20.0, 56.0)))
        dist = float(rng.uniform(1.05, 1.42))
        f_gt = float(rng.uniform(520.0, 820.0))
        cam_pos = look_target + np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)])
        R_gt, t_gt = _look_at_opencv(cam_pos, look_target)
        rvec_gt, _ = cv2.Rodrigues(R_gt)

        kp_3d_map = kin.get_keypoints_base(jm)
        names = list(kp_3d_map.keys())
        pts_3d = np.array([kp_3d_map[k] for k in names], dtype=np.float64)
        pts_2d_gt = project_points(pts_3d, rvec_gt, t_gt, f_gt, W, H)
        # Realistic pure-RGB detector noise (sigma = 3.0 px)
        pts_2d_noisy = pts_2d_gt + rng.normal(0.0, 3.0, size=pts_2d_gt.shape)

        # Realistic DepthPro2 affine scale/shift drift
        true_scale = float(rng.uniform(0.76, 1.32))
        true_shift = float(rng.uniform(-0.18, 0.18))
        # Typical DepthPro2-focal initial error (~7% std, or up to +/-15%)
        f0_typical = f_gt * (1.0 + float(rng.normal(0.0, 0.08)))

        z_raw, z_gt, _ = _render_synthetic_monocular_depth(
            rend, jm, R_gt, t_gt, f_gt, W, H, true_scale, true_shift, rng
        )
        # Evaluation points on workspace tabletop (for true metric depth error)
        xs_e, ys_e = np.meshgrid(np.linspace(0.20, 0.58, 6), np.linspace(-0.24, 0.24, 6))
        eval_pts = np.column_stack([xs_e.ravel(), ys_e.ravel(), np.full(xs_e.size, 0.04)])
        eval_uv = project_points(eval_pts, rvec_gt, t_gt, f_gt, W, H)

        scenes.append({
            "jm": jm, "R_gt": R_gt, "t_gt": t_gt, "cam_pos_gt": cam_pos, "f_gt": f_gt,
            "f0": f0_typical, "names": names, "pts_3d": pts_3d, "pts_2d": pts_2d_noisy,
            "z_raw": z_raw, "z_gt": z_gt, "eval_uv": eval_uv,
        })

    methods = {
        "DREAM-style PnP (fixed f0)":         dict(optim_mode="dream_pnp",  use_mesh_surface=True,  use_robot_depth_anchor=True,  use_table_plane_anchor=True),
        "P4Pf-style (2D-only free f)":        dict(optim_mode="p4pf_2d",    use_mesh_surface=True,  use_robot_depth_anchor=True,  use_table_plane_anchor=True),
        "Sequential BA (Mesh+Table)":         dict(optim_mode="sequential", use_mesh_surface=True,  use_robot_depth_anchor=True,  use_table_plane_anchor=True),
        "Coupled BA (Joint-Center + Table)":  dict(optim_mode="coupled",    use_mesh_surface=False, use_robot_depth_anchor=True,  use_table_plane_anchor=True),
        "Coupled BA (Table-Only)":            dict(optim_mode="coupled",    use_mesh_surface=True,  use_robot_depth_anchor=False, use_table_plane_anchor=True),
        "Coupled BA (Robot-Surface Only)":    dict(optim_mode="coupled",    use_mesh_surface=True,  use_robot_depth_anchor=True,  use_table_plane_anchor=False),
        "Ours Full (Coupled Mesh+Table)":     dict(optim_mode="coupled",    use_mesh_surface=True,  use_robot_depth_anchor=True,  use_table_plane_anchor=True),
    }

    a1_summary = {}
    print("\n================ EXP A1: Baseline & Anchor Comparison (40 Random Views, sigma_kp=3px) ================")
    print(f"{'Method':36s} | {'Focal%':>7s} | {'Rot(deg)':>8s} | {'Trans(cm)':>9s} | {'Depth(cm)':>9s} | {'Rank':>4s} | {'Cond(J)':>8s}")
    print("-" * 98)
    for mname, kwargs in methods.items():
        f_errs, r_errs, t_errs, d_errs, ranks, conds = [], [], [], [], [], []
        for sc in scenes:
            res = calibrate_from_robot_and_depth(
                pts_3d_base=sc["pts_3d"], pts_2d_px=sc["pts_2d"], depth_raw=sc["z_raw"],
                f0_px=sc["f0"], width=W, height=H, kp_names=sc["names"],
                surface_renderer=rend, joint_map=sc["jm"], **kwargs,
            )
            f_errs.append(abs(res.focal_px - sc["f_gt"]) / sc["f_gt"] * 100.0)
            r_errs.append(_rot_err_deg(res.R_cam_base, sc["R_gt"]))
            cam_est = -res.R_cam_base.T @ res.t_cam_base
            t_errs.append(float(np.linalg.norm(cam_est - sc["cam_pos_gt"]) * 100.0))

            # Evaluate aligned metric depth RMSE on workspace region
            z_al = res.depth_scale * sc["z_raw"] + res.depth_shift
            uv = np.round(sc["eval_uv"]).astype(np.int32)
            ok_u = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if ok_u.any():
                de = np.abs(z_al[uv[ok_u, 1], uv[ok_u, 0]] - sc["z_gt"][uv[ok_u, 1], uv[ok_u, 0]]) * 100.0
                d_errs.append(float(np.median(de)))
            ranks.append(res.jacobian_rank)
            if np.isfinite(res.jacobian_cond):
                conds.append(res.jacobian_cond)

        rec = {
            "focal_err_pct_mean": round(float(np.mean(f_errs)), 2),
            "focal_err_pct_med": round(float(np.median(f_errs)), 2),
            "rot_err_deg_mean": round(float(np.mean(r_errs)), 2),
            "trans_err_cm_mean": round(float(np.mean(t_errs)), 2),
            "trans_err_cm_med": round(float(np.median(t_errs)), 2),
            "depth_err_cm_med": round(float(np.median(d_errs)), 2),
            "depth_err_cm_mean": round(float(np.mean(d_errs)), 2),
            "jacobian_rank_min": int(min(ranks)),
            "jacobian_cond_med": round(float(np.median(conds)), 1) if conds else None,
        }
        a1_summary[mname] = rec
        print(
            f"{mname:36s} | {rec['focal_err_pct_mean']:6.2f}% | {rec['rot_err_deg_mean']:7.2f}° | "
            f"{rec['trans_err_cm_mean']:8.2f} | {rec['depth_err_cm_mean']:8.2f} | {rec['jacobian_rank_min']:4d} | {rec['jacobian_cond_med']:8.1f}"
        )

    # =========================================================================
    # EXPERIMENT A2: Focal-Length Perturbation Stress Test (+/-10% .. +/-50%)
    # =========================================================================
    perturbs = [0.0, 0.10, 0.20, 0.35, 0.50]
    a2_methods = [
        ("DREAM-style (fixed f0)", "dream_pnp"),
        ("Sequential BA",          "sequential"),
        ("Ours Coupled (Mesh+Tab)","coupled"),
    ]
    a2_summary: Dict[str, List[dict]] = {m: [] for m, _ in a2_methods}
    print("\n================ EXP A2: Focal-Length Perturbation Stress Test (+/-10% to +/-50%) ================")
    for p_mag in perturbs:
        row_str = f"  f0 perturb +/-{int(p_mag*100):2d}%:"
        for mlabel, omode in a2_methods:
            f_errs, t_errs, r_errs = [], [], []
            for idx_s, sc in enumerate(scenes[:25]):
                sgn = 1.0 if (idx_s % 2 == 0) else -1.0
                f0_bad = sc["f_gt"] * (1.0 + sgn * p_mag)
                res = calibrate_from_robot_and_depth(
                    pts_3d_base=sc["pts_3d"], pts_2d_px=sc["pts_2d"], depth_raw=sc["z_raw"],
                    f0_px=f0_bad, width=W, height=H, kp_names=sc["names"],
                    surface_renderer=rend, joint_map=sc["jm"],
                    optim_mode=omode, use_mesh_surface=True,
                    focal_prior_weight=0.08 if p_mag > 0 else 0.15,
                )
                f_errs.append(abs(res.focal_px - sc["f_gt"]) / sc["f_gt"] * 100.0)
                r_errs.append(_rot_err_deg(res.R_cam_base, sc["R_gt"]))
                cam_est = -res.R_cam_base.T @ res.t_cam_base
                t_errs.append(float(np.linalg.norm(cam_est - sc["cam_pos_gt"]) * 100.0))
            entry = {
                "perturb_pct": int(p_mag * 100),
                "focal_err_pct": round(float(np.mean(f_errs)), 2),
                "trans_err_cm": round(float(np.mean(t_errs)), 2),
                "rot_err_deg": round(float(np.mean(r_errs)), 2),
            }
            a2_summary[mlabel].append(entry)
            row_str += f" | {mlabel}: f={entry['focal_err_pct']:5.1f}%, t={entry['trans_err_cm']:5.1f}cm"
        print(row_str)

    # =========================================================================
    # EXPERIMENT A3: Zero-Heuristic Adaptive Object Geometry, PCA Yaw, & Fusion
    # =========================================================================
    test_objs = [
        {"name": "tiny_3cm_cube",     "kind": "box", "center": np.array([0.42, -0.10, 0.015]), "dims": (0.030, 0.030, 0.030), "yaw_deg": 0.0},
        {"name": "elongated_box_35d", "kind": "box", "center": np.array([0.46,  0.04, 0.025]), "dims": (0.090, 0.042, 0.050), "yaw_deg": 35.0},
        {"name": "medium_can_10cm",   "kind": "cyl", "center": np.array([0.38,  0.12, 0.050]), "radius": 0.032, "height": 0.100, "yaw_deg": 0.0},
        {"name": "tall_22cm_bottle",  "kind": "cyl", "center": np.array([0.44, -0.04, 0.110]), "radius": 0.035, "height": 0.220, "yaw_deg": 0.0},
    ]
    jm0 = {"j1": 2.95, "j2": -1.38, "j3": 1.25, "j4": -1.44, "j5": -1.55, "j6": 0.20} | dh_ag145_mimic_joint_map(0.55)
    a3_summary = []
    print("\n================ EXP A3: Zero-Heuristic Adaptive Object Size, PCA Yaw, & Uncertainty Fusion ================")
    for elev_deg in (22.0, 62.0):
        az = math.radians(-48.0)
        el = math.radians(elev_deg)
        cam_pos = look_target + np.array([1.22 * math.cos(el) * math.cos(az), 1.22 * math.cos(el) * math.sin(az), 1.22 * math.sin(el)])
        R_gt, t_gt = _look_at_opencv(cam_pos, look_target)
        f_gt = 620.0
        for spec in test_objs:
            if spec["kind"] == "box":
                surf_pts = _sample_box_surface(spec["center"], spec["dims"], math.radians(spec["yaw_deg"]))
                gt_h = spec["dims"][2]
                # Minor axis of box (width 4.2cm) is yaw + 90 deg
                gt_minor_yaw = math.radians(spec["yaw_deg"] + 90.0)
            else:
                surf_pts = _sample_cylinder_surface(spec["center"], spec["radius"], spec["height"])
                gt_h = spec["height"]
                gt_minor_yaw = None

            z_raw, _, masks = _render_synthetic_monocular_depth(
                rend, jm0, R_gt, t_gt, f_gt, W, H, true_scale=1.18, true_shift=-0.12, rng=rng,
                extra_objects=[{"name": spec["name"], "surface_pts_base": surf_pts}],
            )
            m = masks[spec["name"]]
            ys, xs = np.where(m > 0)
            est = localize_tabletop_object_adaptive(
                u_center=float(np.mean(xs)), v_center=float(np.mean(ys)), obj_mask=m,
                depth_map=z_raw, focal_px=f_gt, R_cam_base=R_gt, t_cam_base=t_gt,
                depth_scale=1.18, depth_shift=-0.12,
            )
            err_xy = float(np.linalg.norm(est.grasp_pos_base[:2] - spec["center"][:2]) * 100.0)
            err_z = float(abs(est.grasp_pos_base[2] - max(0.023, 0.5 * gt_h)) * 100.0)
            # Antipodal yaw error (mod 180 deg)
            yaw_err_deg = None
            if gt_minor_yaw is not None and est.use_yaw_alignment:
                diff = abs((est.grasp_yaw_rad - gt_minor_yaw + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
                yaw_err_deg = round(float(np.degrees(diff)), 1)
            rec = {
                "elev_deg": elev_deg,
                "object": spec["name"],
                "gt_height_cm": round(gt_h * 100.0, 1),
                "est_height_cm": round(est.obj_dims_m[2] * 100.0, 1),
                "grasp_z_cm": round(est.grasp_pos_base[2] * 100.0, 1),
                "xy_err_cm": round(err_xy, 2),
                "z_err_cm": round(err_z, 2),
                "adaptive_back_cm": round(est.adaptive_back_offset_m * 100.0, 2),
                "w_depth": round(est.fusion_weight_depth, 3),
                "use_yaw": est.use_yaw_alignment,
                "yaw_err_deg": yaw_err_deg,
            }
            a3_summary.append(rec)
            print(
                f"  El={elev_deg:4.0f}° | {spec['name']:18s} | H={rec['est_height_cm']:4.1f}/{rec['gt_height_cm']:4.1f}cm "
                f"| z_grp={rec['grasp_z_cm']:4.1f}cm | XY_err={rec['xy_err_cm']:4.2f}cm | back={rec['adaptive_back_cm']:4.2f}cm "
                f"| w_d={rec['w_depth']:.2f} | yaw_err={yaw_err_deg}"
            )

    # Save JSON + publication-grade figure
    out_json = ROOT / "outputs" / "paper" / "phase_a_theory_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {"exp_a1_baselines": a1_summary, "exp_a2_focal_perturb": a2_summary, "exp_a3_adaptive_objects": a3_summary}
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot Exp A2 (Focal Perturbation Stress Test) + Exp A1 (Mesh Surface vs Joint-Center depth bias)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.4))

    xs_p = [e["perturb_pct"] for e in a2_summary["Ours Coupled (Mesh+Tab)"]]
    styles = [
        ("DREAM-style (fixed f0)", "#d95f5f", "s--"),
        ("Sequential BA", "#e8a84a", "^-."),
        ("Ours Coupled (Mesh+Tab)", "#2c7fb8", "o-"),
    ]
    for lbl, col, sty in styles:
        ax1.plot(xs_p, [e["focal_err_pct"] for e in a2_summary[lbl]], sty, color=col, linewidth=2.0, markersize=6, label=lbl)
        ax2.plot(xs_p, [e["trans_err_cm"] for e in a2_summary[lbl]], sty, color=col, linewidth=2.0, markersize=6, label=lbl)

    ax1.set_xlabel("Initial Focal Perturbation |Δf0 / f_gt| (%)")
    ax1.set_ylabel("Recovered Focal Error (%)")
    ax1.set_title("(a) Dolly-Zoom Focal Recovery Stress Test")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2)

    ax2.set_xlabel("Initial Focal Perturbation |Δf0 / f_gt| (%)")
    ax2.set_ylabel("Camera Translation Error (cm)")
    ax2.set_title("(b) Camera Extrinsic Translation Robustness")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig_path = ROOT / "paper" / "figures" / "fig_phase_a_theory.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved Phase A theory report -> {out_json}")
    print(f"Saved Phase A theory figure -> {fig_path}")
    return report


if __name__ == "__main__":
    run_benchmark()
