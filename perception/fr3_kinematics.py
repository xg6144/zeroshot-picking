"""Exact forward kinematics for Fairino FR3 + DH 105-145 parsed directly from URDF.

Computes 3D link/joint positions in the robot `base_link` frame so perception
matches Isaac Sim geometry with zero modeling discrepancy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


def _rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = a
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _make_tf(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


@dataclass
class JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_tf: np.ndarray
    axis: np.ndarray
    mimic_joint: Optional[str] = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


def dh_ag145_mimic_joint_map(finger1_q: float) -> Dict[str, float]:
    """Compute exact joint targets for all 8 DH AG-145 4-bar linkage joints.

    finger1_q in [0.0, 0.6] rad:
      0.0 -> closed (tips together)
      0.55..0.60 -> wide open (~145 mm stroke)
    """
    q = float(np.clip(finger1_q, 0.0, 0.6))
    return {
        "finger1_joint": q,
        "finger1_finger_joint": 0.5 * q,
        "finger1_inner_knuckle_joint": 1.49 * q,
        "finger1_finger_tip_joint": 1.49 * q,
        "finger2_joint": q,
        "finger2_finger_joint": 0.5 * q,
        "finger2_inner_knuckle_joint": 1.49 * q,
        "finger2_finger_tip_joint": 1.49 * q,
    }


class FR3DH145Kinematics:
    """URDF-backed forward kinematics for Fairino FR3 + Real DH AG-145 gripper."""

    KEYPOINT_LINKS: List[str] = [
        "base_link",
        "upperarm_link",
        "forearm_link",
        "wrist1_link",
        "wrist2_link",
        "wrist3_link",
        "gripper_base_link",
        "finger1_finger_tip_link",
        "finger2_finger_tip_link",
        "tcp_link",
    ]

    def __init__(self, urdf_path: Path | str | None = None) -> None:
        if urdf_path is None:
            urdf_path = (
                Path(__file__).resolve().parent.parent
                / "assets"
                / "fr3_dh145"
                / "fr3_dh145.urdf"
            )
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF not found: {self.urdf_path}")

        self.joints: List[JointSpec] = []
        self._parse_urdf()

    def _parse_urdf(self) -> None:
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        for j_elem in root.findall("joint"):
            name = j_elem.attrib["name"]
            jtype = j_elem.attrib["type"]
            parent = j_elem.find("parent").attrib["link"]
            child = j_elem.find("child").attrib["link"]

            orig_elem = j_elem.find("origin")
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if orig_elem is not None:
                if "xyz" in orig_elem.attrib:
                    xyz = [float(v) for v in orig_elem.attrib["xyz"].split()]
                if "rpy" in orig_elem.attrib:
                    rpy = [float(v) for v in orig_elem.attrib["rpy"].split()]

            axis_elem = j_elem.find("axis")
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if axis_elem is not None and "xyz" in axis_elem.attrib:
                axis = np.array([float(v) for v in axis_elem.attrib["xyz"].split()], dtype=np.float64)

            mimic_elem = j_elem.find("mimic")
            mimic_joint = None
            mimic_mult = 1.0
            mimic_off = 0.0
            if mimic_elem is not None:
                mimic_joint = mimic_elem.attrib.get("joint")
                mimic_mult = float(mimic_elem.attrib.get("multiplier", "1.0"))
                mimic_off = float(mimic_elem.attrib.get("offset", "0.0"))

            origin_tf = _make_tf(_rpy_to_matrix(rpy), np.array(xyz, dtype=np.float64))
            self.joints.append(
                JointSpec(
                    name=name,
                    joint_type=jtype,
                    parent=parent,
                    child=child,
                    origin_tf=origin_tf,
                    axis=axis,
                    mimic_joint=mimic_joint,
                    mimic_multiplier=mimic_mult,
                    mimic_offset=mimic_off,
                )
            )

    def _resolve_joint_values(self, joint_map: Dict[str, float]) -> Dict[str, float]:
        """Resolve mimic joint chains if only the driver joint (e.g. finger1_joint) is provided."""
        vals = {k: float(v) for k, v in joint_map.items()}
        if "finger1_joint" in vals:
            for k, v in dh_ag145_mimic_joint_map(vals["finger1_joint"]).items():
                if k not in vals:
                    vals[k] = v
        for _ in range(4):
            for j in self.joints:
                if j.name not in vals and j.mimic_joint and j.mimic_joint in vals:
                    vals[j.name] = vals[j.mimic_joint] * j.mimic_multiplier + j.mimic_offset
        return vals

    def forward_kinematics(self, joint_map: Dict[str, float]) -> Dict[str, np.ndarray]:
        """Return 4x4 homogeneous transforms T_base_link for every link."""
        resolved = self._resolve_joint_values(joint_map)
        tfs: Dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=np.float64)}
        remaining = list(self.joints)
        for _ in range(len(self.joints) + 2):
            next_remaining = []
            for j in remaining:
                if j.parent not in tfs:
                    next_remaining.append(j)
                    continue
                q_val = float(resolved.get(j.name, 0.0))
                if j.joint_type in ("revolute", "continuous"):
                    motion = _make_tf(_axis_angle_to_matrix(j.axis, q_val), np.zeros(3))
                elif j.joint_type == "prismatic":
                    motion = _make_tf(np.eye(3), j.axis * q_val)
                else:
                    motion = np.eye(4, dtype=np.float64)
                tfs[j.child] = tfs[j.parent] @ j.origin_tf @ motion
            remaining = next_remaining
            if not remaining:
                break
        return tfs

    def get_keypoints_base(self, joint_map: Dict[str, float]) -> Dict[str, np.ndarray]:
        """Return 3D coordinates (meters) of key robot landmarks in base_link frame."""
        tfs = self.forward_kinematics(joint_map)
        out: Dict[str, np.ndarray] = {}
        for link_name in self.KEYPOINT_LINKS:
            if link_name in tfs:
                out[link_name] = tfs[link_name][:3, 3].copy()
        # Add synthetic mid-link points for richer non-coplanar 3D geometry
        if "upperarm_link" in out and "forearm_link" in out:
            out["upperarm_mid"] = 0.5 * (out["upperarm_link"] + out["forearm_link"])
        if "forearm_link" in out and "wrist1_link" in out:
            out["forearm_mid"] = 0.5 * (out["forearm_link"] + out["wrist1_link"])
        return out

    ARM_JOINTS: List[str] = ["j1", "j2", "j3", "j4", "j5", "j6"]
    ARM_LOWER = np.array([-3.05, -4.60, -2.80, -4.60, -3.05, -3.05], dtype=np.float64)
    ARM_UPPER = np.array([3.05, 1.45, 2.80, 1.45, 3.05, 3.05], dtype=np.float64)

    def solve_ik_topdown(
        self,
        target_tcp_pos: Sequence[float],
        q_seed: Optional[Dict[str, float]] = None,
        desired_tool_z: Sequence[float] = (0.0, 0.0, -1.0),
        desired_tool_x: Optional[Sequence[float]] = None,
    ) -> Tuple[Dict[str, float], float, float]:
        """Solve 6-DoF IK for tcp_link position + top-down approach axis (+ optional antipodal grasp yaw).

        Args:
            target_tcp_pos: Desired 3D TCP position in base_link frame (meters).
            q_seed: Seed joint map for smooth minimal motion.
            desired_tool_z: Desired gripper approach axis (+Z of tcp_link, default downward [0, 0, -1]).
            desired_tool_x: Optional desired gripper closing axis (+X of tcp_link, 180-deg symmetric).
                            Automatically selects the antipodal sign (+/-) closest to the seed pose.

        Returns:
            (joint_map, pos_err_m, ori_err_deg)
        """
        target_p = np.asarray(target_tcp_pos, dtype=np.float64)
        z_des = np.asarray(desired_tool_z, dtype=np.float64)
        z_des = z_des / (np.linalg.norm(z_des) + 1e-12)

        if q_seed is None:
            q0 = np.array([2.85, -1.05, 1.35, -1.85, -1.45, 0.30], dtype=np.float64)
        else:
            q0 = np.array([float(q_seed.get(n, 0.0)) for n in self.ARM_JOINTS], dtype=np.float64)
        q0 = np.clip(q0, self.ARM_LOWER + 1e-3, self.ARM_UPPER - 1e-3)

        x_des: Optional[np.ndarray] = None
        if desired_tool_x is not None:
            xv = np.asarray(desired_tool_x, dtype=np.float64)
            # Project orthogonal to z_des to guarantee an orthonormal target frame
            xv = xv - np.dot(xv, z_des) * z_des
            xn = float(np.linalg.norm(xv))
            if xn > 1e-6:
                xv = xv / xn
                # Pick antipodal sign (+/- xv) closest to seed tool_x to avoid unnecessary 180-deg wrist flips
                T_seed = self.forward_kinematics({n: float(q0[i]) for i, n in enumerate(self.ARM_JOINTS)})["tcp_link"]
                if float(np.dot(T_seed[:3, 0], xv)) < 0.0:
                    xv = -xv
                x_des = xv

        def res(q_vec: np.ndarray) -> np.ndarray:
            jm = {n: float(q_vec[i]) for i, n in enumerate(self.ARM_JOINTS)}
            tfs = self.forward_kinematics(jm)
            T_tcp = tfs["tcp_link"]
            p_err = (T_tcp[:3, 3] - target_p) * 10.0  # position priority
            z_cur = T_tcp[:3, 2]
            o_err = (z_cur - z_des) * 1.5             # top-down orientation
            reg = (q_vec - q0) * 0.02                 # smooth minimal joint motion
            if x_des is not None:
                x_err = (T_tcp[:3, 0] - x_des) * 0.85  # antipodal grasp yaw alignment
                return np.concatenate([p_err, o_err, x_err, reg])
            return np.concatenate([p_err, o_err, reg])

        def _run_seed(seed_vec: np.ndarray):
            opt = least_squares(
                res,
                seed_vec,
                bounds=(self.ARM_LOWER, self.ARM_UPPER),
                method="trf",
                ftol=1e-6,
                xtol=1e-6,
                max_nfev=150,
            )
            jm_s = {n: float(opt.x[i]) for i, n in enumerate(self.ARM_JOINTS)}
            T_s = self.forward_kinematics(jm_s)["tcp_link"]
            pe = float(np.linalg.norm(T_s[:3, 3] - target_p))
            ca = float(np.clip(np.dot(T_s[:3, 2], z_des), -1.0, 1.0))
            oe = float(np.degrees(np.arccos(ca)))
            return jm_s, pe, oe

        best = _run_seed(q0)
        if best[1] > 0.002:
            for j1_cand in (-2.75, 2.75, float(np.arctan2(-target_p[1], -target_p[0]))):
                q_alt = q0.copy()
                q_alt[0] = float(np.clip(j1_cand, self.ARM_LOWER[0] + 1e-3, self.ARM_UPPER[0] - 1e-3))
                alt = _run_seed(q_alt)
                if alt[1] < best[1]:
                    best = alt
        return best
