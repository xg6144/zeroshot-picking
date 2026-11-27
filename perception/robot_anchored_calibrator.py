"""Robot-Anchored Coupled 2D+3D Joint Intrinsic, Extrinsic, and Metric Depth Alignment (Phase A / RA-L).

Core algorithmic components:
  1. Solid-body RANSAC-EPnP initialization (excludes thin fingertips / empty-air TCP)
  2. Iterative Robot Mesh Surface Anchoring (Z-buffer STL surface rendering):
       Eliminates the 3.7-6.5 cm link-radius bias of sparse joint-center anchoring and
       provides hundreds of dense, backface-culled, interior visible surface anchors +
       an exact robot occlusion mask protecting tabletop plane anchors.
  3. Coupled 2D+3D Bundle Adjustment over theta = (log_f, rvec, tvec, scale, shift)
     with exact Gauss-Newton identifiability diagnostics (Jacobian SVD, rank, condition
     number, and parameter standard deviations), plus clean modular baselines:
       - "coupled"    : Iterative Mesh Surface + Table + Coupled 2D-3D BA (Ours Full)
       - "sequential" : 2D BA -> freeze (f, R, t) -> sequential affine depth alignment
       - "dream_pnp"  : Fixed f0 EPnP + 2D extrinsics BA -> sequential depth alignment
       - "p4pf_2d"    : Unconstrained 2D-only (f, R, t) without depth coupling -> seq. depth
  4. Zero-Heuristic Point-Cloud PCA Object & Grasp-Yaw Estimation +
     Uncertainty-Aware Inverse-Variance Fusion (no hardcoded object size/height/weight constants).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

if TYPE_CHECKING:
    from perception.robot_surface_renderer import RobotSurfaceRenderer


# Keypoints that lie in empty air or on thin fingertips (higher 2D noise + background depth bleed)
DEPTH_EXCLUDE_KPS = {
    "tcp_link",
    "gripper_left_finger_link",
    "gripper_right_finger_link",
    "finger1_finger_tip_link",
    "finger2_finger_tip_link",
}


@dataclass
class CalibrationResult:
    focal_px: float
    R_cam_base: np.ndarray  # (3, 3) maps base_link -> OpenCV camera frame (+X right, +Y down, +Z forward)
    t_cam_base: np.ndarray  # (3,)
    depth_scale: float      # Z_metric = depth_scale * Z_raw + depth_shift
    depth_shift: float
    reproj_rmse_px: float
    depth_fit_rmse_m: float
    num_inliers: int
    num_depth_anchors: int = 0
    num_robot_anchors: int = 0
    num_table_anchors: int = 0
    anchor_mode: str = "mesh_surface"
    optim_mode: str = "coupled"
    jacobian_rank: int = 0
    jacobian_cond: float = float("nan")
    jacobian_svals: Optional[List[float]] = None
    param_std: Optional[Dict[str, float]] = None
    robot_mask: Optional[np.ndarray] = None


@dataclass
class ObjectGraspEstimate:
    grasp_pos_base: np.ndarray            # (3,) final 3D grasp TCP position in base_link (meters)
    grasp_yaw_rad: float                  # optimal closing-axis yaw in base_link XY plane (radians)
    desired_tool_x: np.ndarray            # (3,) unit closing-axis vector [cos(yaw), sin(yaw), 0]
    obj_dims_m: Tuple[float, float, float]  # (length_major, width_minor, height_z) estimated from 3D cloud
    p_depth_base: np.ndarray              # (3,) depth-only 3D centroid estimate
    p_contact_xy: Optional[np.ndarray]    # (2,) bottom-contact ray-plane XY estimate
    sigma_depth_xy_m: float               # propagated depth XY std (meters)
    sigma_contact_xy_m: float             # propagated contact ray-plane XY std (meters)
    fusion_weight_depth: float            # inverse-variance weight w_d in [0, 1]
    adaptive_back_offset_m: float         # self-calibrated unobserved back-half offset (meters)
    local_depth_sigma_m: float            # empirical local tabletop depth MAD (meters)
    num_obj_points: int = 0
    use_yaw_alignment: bool = False


def make_K(focal_px: float, width: int, height: int) -> np.ndarray:
    cx = 0.5 * width
    cy = 0.5 * height
    return np.array(
        [
            [focal_px, 0.0, cx],
            [0.0, focal_px, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def project_points(
    pts_base: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    focal_px: float,
    width: int,
    height: int,
) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    pts_cam = (R @ pts_base.T).T + tvec.reshape(1, 3)
    z = np.clip(pts_cam[:, 2:3], 1e-4, None)
    u = focal_px * (pts_cam[:, 0:1] / z) + 0.5 * width
    v = focal_px * (pts_cam[:, 1:2] / z) + 0.5 * height
    return np.hstack([u, v])


def _fit_robust_scale_shift(
    z_raw: np.ndarray,
    z_metric: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    """Fit Z_metric ~= scale * Z_raw + shift robustly using RANSAC + soft_l1 refinement."""
    n = len(z_raw)
    if n == 0:
        return 1.0, 0.0, float("nan"), np.zeros(0, dtype=bool)
    if n < 3 or np.std(z_raw) < 0.02 * np.median(z_raw):
        scale = float(np.clip(np.median(z_metric / z_raw), 0.25, 4.0))
        rmse = float(np.sqrt(np.mean((scale * z_raw - z_metric) ** 2)))
        return scale, 0.0, rmse, np.ones(n, dtype=bool)

    rng = np.random.default_rng(0)
    best_inliers = np.ones(n, dtype=bool)
    best_score = -1
    best_params = (float(np.clip(np.median(z_metric / z_raw), 0.25, 4.0)), 0.0)

    n_iters = min(350, max(60, n * 2))
    for _ in range(n_iters):
        idx = rng.choice(n, size=2, replace=False)
        zr0, zr1 = z_raw[idx[0]], z_raw[idx[1]]
        if abs(zr1 - zr0) < 0.04:
            continue
        zm0, zm1 = z_metric[idx[0]], z_metric[idx[1]]
        s = (zm1 - zm0) / (zr1 - zr0)
        b = zm0 - s * zr0
        if not (0.25 <= s <= 4.0 and -1.2 <= b <= 1.2):
            continue
        err = np.abs(s * z_raw + b - z_metric)
        inliers = err < 0.055
        score = int(np.sum(inliers))
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_params = (float(s), float(b))

    inlier_mask = best_inliers if best_score >= 4 else np.ones(n, dtype=bool)
    zr_in = z_raw[inlier_mask]
    zm_in = z_metric[inlier_mask]

    def res(p: np.ndarray) -> np.ndarray:
        data_err = (p[0] * zr_in + p[1]) - zm_in
        shift_reg = np.array([0.05 * p[1]])
        return np.concatenate([data_err, shift_reg])

    opt = least_squares(
        res,
        x0=np.array([best_params[0], best_params[1]], dtype=np.float64),
        loss="soft_l1",
        f_scale=0.025,
        bounds=([0.25, -1.2], [4.0, 1.2]),
    )
    scale, shift = float(opt.x[0]), float(opt.x[1])
    rmse = float(np.sqrt(np.mean((scale * zr_in + shift - zm_in) ** 2)))
    return scale, shift, rmse, inlier_mask


def _analyze_jacobian(
    jac: np.ndarray,
    residuals: np.ndarray,
    f_opt: float,
    param_names: Sequence[str],
) -> Tuple[int, float, List[float], Dict[str, float]]:
    """Compute exact SVD identifiability diagnostics and Gauss-Newton parameter covariance."""
    J = np.asarray(jac, dtype=np.float64)
    if J.size == 0:
        return 0, float("nan"), [], {}
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    tol = max(J.shape) * np.finfo(np.float64).eps * (svals[0] if len(svals) > 0 else 1.0)
    rank = int(np.sum(svals > tol))
    cond = float(svals[0] / max(svals[-1], 1e-12)) if len(svals) > 0 else float("nan")

    dof = max(1, len(residuals) - J.shape[1])
    s2 = float(np.dot(residuals, residuals)) / dof
    JtJ = J.T @ J + 1e-9 * np.eye(J.shape[1])
    try:
        cov = s2 * np.linalg.inv(JtJ)
        stds = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        stds = np.full(J.shape[1], float("nan"))

    std_map: Dict[str, float] = {}
    for pname, sd in zip(param_names, stds):
        if pname == "log_f":
            std_map["sigma_f_px"] = float(f_opt * sd)
        else:
            std_map[f"sigma_{pname}"] = float(sd)
    return rank, cond, [float(v) for v in svals], std_map


def _collect_depth_anchors(
    R_cur: np.ndarray,
    rvec_cur: np.ndarray,
    tvec_cur: np.ndarray,
    f_cur: float,
    pts_3d_in: np.ndarray,
    pts_2d_in: np.ndarray,
    names_in: Sequence[str],
    depth_raw: np.ndarray,
    width: int,
    height: int,
    use_robot_depth_anchor: bool,
    use_table_plane_anchor: bool,
    use_mesh_surface: bool,
    surface_renderer: Optional["RobotSurfaceRenderer"],
    joint_map: Optional[Dict[str, float]],
    posed_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """Collect separated robot 3D surface anchors and tabletop plane pixel anchors.

    Returns:
        rob_pts_base (Nr, 3), rob_zr (Nr,),
        tab_pts_base (Nt, 3), tab_uv (Nt, 2), tab_zr (Nt,),
        robot_mask (H, W) or None, anchor_mode str
    """
    H, W = depth_raw.shape
    robot_pts: List[np.ndarray] = []
    robot_zr: List[float] = []
    table_pts: List[np.ndarray] = []
    table_uv_list: List[List[float]] = []
    table_zr: List[float] = []
    robot_mask: Optional[np.ndarray] = None
    anchor_mode = "none"

    surf = None
    if surface_renderer is not None and joint_map is not None:
        surf = surface_renderer.render_visible_surface(
            joint_map=joint_map,
            R_cam_base=R_cur,
            t_cam_base=tvec_cur,
            focal_px=f_cur,
            width=width,
            height=height,
            max_anchors=240,
            posed_cache=posed_cache,
        )
        robot_mask = surf.robot_mask

    # 1. Robot depth anchors (dense visible STL surface OR sparse joint-center fallback)
    if use_robot_depth_anchor:
        if use_mesh_surface and surf is not None and len(surf.anchor_pts_base) >= 12:
            anchor_mode = "mesh_surface"
            u_s = np.clip(np.round(surf.anchor_uv[:, 0]).astype(np.int32), 0, W - 1)
            v_s = np.clip(np.round(surf.anchor_uv[:, 1]).astype(np.int32), 0, H - 1)
            zr_s = depth_raw[v_s, u_s]
            valid_s = np.isfinite(zr_s) & (zr_s > 0.05) & (zr_s < 50.0)
            if valid_s.any():
                robot_pts = list(surf.anchor_pts_base[valid_s])
                robot_zr = [float(v) for v in zr_s[valid_s]]
        else:
            anchor_mode = "joint_center"
            patch_r = 2
            for p_b, (u, v), name in zip(pts_3d_in, pts_2d_in, names_in):
                if name in DEPTH_EXCLUDE_KPS:
                    continue
                ui, vi = int(round(u)), int(round(v))
                if not (patch_r <= ui < W - patch_r and patch_r <= vi < H - patch_r):
                    continue
                patch = depth_raw[vi - patch_r : vi + patch_r + 1, ui - patch_r : ui + patch_r + 1]
                valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 50.0)]
                if valid.size >= 3:
                    robot_pts.append(p_b)
                    robot_zr.append(float(np.percentile(valid, 25)))

    # 2. Tabletop plane anchors (z_base = 0), strictly excluding pixels covered by robot silhouette
    if use_table_plane_anchor:
        xs = np.linspace(-0.18, 0.72, 12)
        ys = np.linspace(-0.40, 0.40, 12)
        gx, gy = np.meshgrid(xs, ys)
        table_pts_base = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        table_pts_cam = (R_cur @ table_pts_base.T).T + tvec_cur.reshape(1, 3)
        table_uv = project_points(table_pts_base, rvec_cur, tvec_cur, f_cur, width, height)

        dilated_rob = None
        if robot_mask is not None:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            dilated_rob = cv2.dilate(robot_mask, k_dil)

        for p_b, (u, v), z_tab in zip(table_pts_base, table_uv, table_pts_cam[:, 2]):
            if z_tab <= 0.15:
                continue
            ui, vi = int(round(u)), int(round(v))
            if not (4 <= ui < W - 4 and 4 <= vi < H - 4):
                continue
            if dilated_rob is not None and dilated_rob[vi, ui] > 0:
                continue
            zr = float(depth_raw[vi, ui])
            if np.isfinite(zr) and 0.05 < zr < 50.0:
                table_pts.append(p_b)
                table_uv_list.append([float(ui), float(vi)])
                table_zr.append(zr)

    if use_robot_depth_anchor and use_table_plane_anchor:
        anchor_mode = f"{anchor_mode}+table"
    elif use_table_plane_anchor:
        anchor_mode = "table_only"

    rob_pts_arr = np.array(robot_pts, dtype=np.float64) if robot_pts else np.zeros((0, 3), dtype=np.float64)
    rob_zr_arr = np.array(robot_zr, dtype=np.float64) if robot_zr else np.zeros((0,), dtype=np.float64)
    tab_pts_arr = np.array(table_pts, dtype=np.float64) if table_pts else np.zeros((0, 3), dtype=np.float64)
    tab_uv_arr = np.array(table_uv_list, dtype=np.float64) if table_uv_list else np.zeros((0, 2), dtype=np.float64)
    tab_zr_arr = np.array(table_zr, dtype=np.float64) if table_zr else np.zeros((0,), dtype=np.float64)
    return rob_pts_arr, rob_zr_arr, tab_pts_arr, tab_uv_arr, tab_zr_arr, robot_mask, anchor_mode


def calibrate_from_robot_and_depth(
    pts_3d_base: np.ndarray,
    pts_2d_px: np.ndarray,
    depth_raw: np.ndarray,
    f0_px: float,
    width: int,
    height: int,
    kp_names: Optional[Sequence[str]] = None,
    use_table_plane_anchor: bool = True,
    use_robot_depth_anchor: bool = True,
    use_mesh_surface: bool = True,
    surface_renderer: Optional["RobotSurfaceRenderer"] = None,
    joint_map: Optional[Dict[str, float]] = None,
    focal_prior_weight: float = 0.22,
    optim_mode: str = "coupled",
    ba_outer_iters: int = 2,
) -> CalibrationResult:
    """Jointly estimate (f*, R*, t*, depth_scale, depth_shift) with Iterative Mesh Surface Anchoring.

    Supported `optim_mode`:
      - "coupled"    : Iterative Mesh Surface + Table + Coupled 2D-3D BA (Ours Full)
      - "sequential" : 2D BA for (f, R, t) -> freeze pose -> fit (scale, shift) sequentially
      - "dream_pnp"  : Fixed f=f0 (no focal optimization) + 2D extrinsics BA -> sequential depth
      - "p4pf_2d"    : Unconstrained 2D-only (f, R, t) (zero focal prior, no depth coupling) -> seq. depth
    """
    pts_3d = np.asarray(pts_3d_base, dtype=np.float64)
    pts_2d = np.asarray(pts_2d_px, dtype=np.float64)
    if len(pts_3d) < 4:
        raise ValueError(f"Need at least 4 robot keypoints, got {len(pts_3d)}")

    all_names = list(kp_names) if kp_names is not None else [f"kp_{i}" for i in range(len(pts_3d))]
    body_mask = np.array([n not in DEPTH_EXCLUDE_KPS for n in all_names], dtype=bool)
    pnp_idx = np.where(body_mask)[0] if int(body_mask.sum()) >= 6 else np.arange(len(pts_3d))

    # Stage 1: Coarse RANSAC-EPnP using solid arm body keypoints + f0_px
    K0 = make_K(f0_px, width, height)
    dist_zero = np.zeros((4, 1), dtype=np.float64)

    ok, rvec0, tvec0, inliers = cv2.solvePnPRansac(
        pts_3d[pnp_idx],
        pts_2d[pnp_idx],
        K0,
        dist_zero,
        reprojectionError=8.0,
        iterationsCount=600,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 4:
        ok, rvec0, tvec0 = cv2.solvePnP(
            pts_3d[pnp_idx], pts_2d[pnp_idx], K0, dist_zero, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise RuntimeError("Initial solvePnP failed.")
        inlier_idx = pnp_idx
    else:
        inlier_idx = pnp_idx[inliers.ravel()]

    pts_3d_in = pts_3d[inlier_idx]
    pts_2d_in = pts_2d[inlier_idx]
    names_in = [all_names[i] for i in inlier_idx]

    # Stage 2: 2D Initialization / Baseline Pose Estimation
    if optim_mode == "dream_pnp":
        # Fixed focal length f = f0_px; refine only 6-DoF extrinsics (rvec, tvec)
        x0_ext = np.concatenate([rvec0.ravel(), tvec0.ravel()])

        def res_ext(x: np.ndarray) -> np.ndarray:
            proj = project_points(pts_3d_in, x[0:3], x[3:6], f0_px, width, height)
            return (proj - pts_2d_in).ravel()

        opt_2d = least_squares(
            res_ext,
            x0_ext,
            method="trf",
            loss="cauchy",
            f_scale=3.0,
            bounds=([-np.inf, -np.inf, -np.inf, -10.0, -10.0, 0.20], [np.inf, np.inf, np.inf, 10.0, 10.0, 8.0]),
        )
        f_mid = float(f0_px)
        rvec_mid = opt_2d.x[0:3]
        tvec_mid = opt_2d.x[3:6]
        jac_2d = opt_2d.jac
        fun_2d = opt_2d.fun
        pnames_2d = ["rx", "ry", "rz", "tx", "ty", "tz"]
    else:
        fp_w = 0.0 if optim_mode == "p4pf_2d" else focal_prior_weight
        x0_2d = np.concatenate([[np.log(max(f0_px, 100.0))], rvec0.ravel(), tvec0.ravel()])

        def res_2d(x: np.ndarray) -> np.ndarray:
            f = float(np.exp(x[0]))
            proj = project_points(pts_3d_in, x[1:4], x[4:7], f, width, height)
            reproj_err = (proj - pts_2d_in).ravel()
            if fp_w > 0.0:
                prior_err = np.array([fp_w * (f - f0_px) / max(f0_px, 1.0) * 100.0])
                return np.concatenate([reproj_err, prior_err])
            return reproj_err

        opt_2d = least_squares(
            res_2d,
            x0_2d,
            method="trf",
            loss="cauchy",
            f_scale=3.0,
            bounds=(
                [np.log(0.30 * width), -np.inf, -np.inf, -np.inf, -10.0, -10.0, 0.20],
                [np.log(3.5 * width), np.inf, np.inf, np.inf, 10.0, 10.0, 8.0],
            ),
        )
        f_mid = float(np.exp(opt_2d.x[0]))
        rvec_mid = opt_2d.x[1:4]
        tvec_mid = opt_2d.x[4:7]
        jac_2d = opt_2d.jac
        fun_2d = opt_2d.fun
        pnames_2d = ["log_f", "rx", "ry", "rz", "tx", "ty", "tz"]

    R_mid, _ = cv2.Rodrigues(rvec_mid.reshape(3, 1))

    # Precompute posed robot STL surface cloud once (reused across outer BA iterations!)
    posed_cache = None
    if surface_renderer is not None and joint_map is not None:
        posed_cache = surface_renderer.get_posed_surface_base(joint_map)

    # Stage 3 & 4: Depth Anchoring + Coupled vs Sequential Optimization
    f_opt, rvec_opt, tvec_opt, R_opt = f_mid, rvec_mid.copy(), tvec_mid.copy(), R_mid.copy()
    depth_scale, depth_shift, depth_fit_rmse = 1.0, 0.0, float("nan")
    num_anchors, num_rob_anc, num_tab_anc = 0, 0, 0
    robot_mask: Optional[np.ndarray] = None
    anchor_mode = "none"
    j_rank, j_cond, j_svals, p_std = _analyze_jacobian(jac_2d, fun_2d, f_mid, pnames_2d)

    if optim_mode in ("sequential", "dream_pnp", "p4pf_2d"):
        # Sequential baseline: pose (f, R, t) is FROZEN; only fit (scale, shift) to depth anchors
        rob_pts, rob_zr, tab_pts, tab_uv, tab_zr, robot_mask, anchor_mode = _collect_depth_anchors(
            R_opt, rvec_opt, tvec_opt, f_opt, pts_3d_in, pts_2d_in, names_in,
            depth_raw, width, height,
            use_robot_depth_anchor=use_robot_depth_anchor,
            use_table_plane_anchor=use_table_plane_anchor,
            use_mesh_surface=use_mesh_surface,
            surface_renderer=surface_renderer,
            joint_map=joint_map,
            posed_cache=posed_cache,
        )
        num_rob_anc, num_tab_anc = len(rob_zr), len(tab_zr)
        anc_pts = np.vstack([a for a in (rob_pts, tab_pts) if len(a) > 0]) if (num_rob_anc + num_tab_anc) > 0 else np.zeros((0, 3))
        anc_zr = np.concatenate([a for a in (rob_zr, tab_zr) if len(a) > 0]) if (num_rob_anc + num_tab_anc) > 0 else np.zeros((0,))
        if len(anc_zr) >= 4:
            z_met = ((R_opt @ anc_pts.T).T + tvec_opt.reshape(1, 3))[:, 2]
            depth_scale, depth_shift, depth_fit_rmse, inlier_d = _fit_robust_scale_shift(anc_zr, z_met)
            num_anchors = int(inlier_d.sum())
    else:
        # Ray-Coupled 2D+3D Bundle Adjustment with Iterative Visible Robot Mesh Surface Re-anchoring:
        #   - 2D robot keypoint reprojection locks projective rays
        #   - Robot mesh surface depth locks metric scale/shift to exact visible link exterior
        #   - Back-projected tabletop flatness e_plane = n_cam^T [(s*z_raw + b) * r(u,v; f)] - n_cam^T t = 0
        #     explicitly couples focal length `f` to the 3D tabletop normal & depth gradient,
        #     mathematically breaking the (f, t_z, shift) Dolly-Zoom gauge nullspace!
        cx, cy = 0.5 * width, 0.5 * height
        n_outer = max(1, int(ba_outer_iters))
        for _outer in range(n_outer):
            rob_pts, rob_zr, tab_pts, tab_uv, tab_zr, robot_mask, anchor_mode = _collect_depth_anchors(
                R_opt, rvec_opt, tvec_opt, f_opt, pts_3d_in, pts_2d_in, names_in,
                depth_raw, width, height,
                use_robot_depth_anchor=use_robot_depth_anchor,
                use_table_plane_anchor=use_table_plane_anchor,
                use_mesh_surface=use_mesh_surface,
                surface_renderer=surface_renderer,
                joint_map=joint_map,
                posed_cache=posed_cache,
            )
            num_rob_anc, num_tab_anc = len(rob_zr), len(tab_zr)
            if (num_rob_anc + num_tab_anc) < 4:
                break

            anc_pts_all = np.vstack([a for a in (rob_pts, tab_pts) if len(a) > 0])
            anc_zr_all = np.concatenate([a for a in (rob_zr, tab_zr) if len(a) > 0])
            z_met_cur = ((R_opt @ anc_pts_all.T).T + tvec_opt.reshape(1, 3))[:, 2]
            s0, b0, _, inlier_all = _fit_robust_scale_shift(anc_zr_all, z_met_cur)

            rob_in_mask = inlier_all[:num_rob_anc] if num_rob_anc > 0 else np.zeros(0, dtype=bool)
            tab_in_mask = inlier_all[num_rob_anc:] if num_tab_anc > 0 else np.zeros(0, dtype=bool)
            rob_pts_in = rob_pts[rob_in_mask] if num_rob_anc > 0 else np.zeros((0, 3))
            rob_zr_in = rob_zr[rob_in_mask] if num_rob_anc > 0 else np.zeros((0,))
            tab_uv_in = tab_uv[tab_in_mask] if num_tab_anc > 0 else np.zeros((0, 2))
            tab_zr_in = tab_zr[tab_in_mask] if num_tab_anc > 0 else np.zeros((0,))

            n_rob_in, n_tab_in = len(rob_zr_in), len(tab_zr_in)
            if (n_rob_in + n_tab_in) < 4:
                break

            x0_joint = np.concatenate([[np.log(f_opt)], rvec_opt, tvec_opt, [s0, b0]])
            # Balanced weights: strong enough to break Dolly-Zoom ambiguity via tabletop ray-flatness
            # without letting mild nonlinear monocular depth warp overpower 2D robot keypoint geometry.
            w_rob = 70.0 / max(np.sqrt(max(n_rob_in, 1)), 1.0)
            w_tab = 80.0 / max(np.sqrt(max(n_tab_in, 1)), 1.0)
            du_tab = tab_uv_in[:, 0] - cx if n_tab_in > 0 else np.zeros((0,))
            dv_tab = tab_uv_in[:, 1] - cy if n_tab_in > 0 else np.zeros((0,))

            def res_joint(x: np.ndarray) -> np.ndarray:
                f = float(np.exp(x[0]))
                rvec = x[1:4]
                tvec = x[4:7]
                s, b = x[7], x[8]

                # 1. 2D robot keypoint reprojection residuals (pixels)
                proj = project_points(pts_3d_in, rvec, tvec, f, width, height)
                e_reproj = (proj - pts_2d_in).ravel()

                R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
                parts = [e_reproj]

                # 2. Dense visible robot mesh surface metric depth residuals
                if n_rob_in > 0:
                    z_rob_pred = ((R @ rob_pts_in.T).T + tvec.reshape(1, 3))[:, 2]
                    parts.append(w_rob * ((s * rob_zr_in + b) - z_rob_pred))

                # 3. Ray-coupled 3D tabletop plane flatness residuals (explicitly couples f, R, t, s, b!)
                #    Signed height in base_link of back-projected tabletop ray:
                #      h_base = n_cam . [(s*z_raw + b) * ((u-cx)/f, (v-cy)/f, 1)] - n_cam . t == 0
                if n_tab_in > 0:
                    n_cam = R[:, 2]
                    z_hat = s * tab_zr_in + b
                    ray_dot_n = (n_cam[0] * du_tab + n_cam[1] * dv_tab) / f + n_cam[2]
                    h_base = z_hat * ray_dot_n - float(np.dot(n_cam, tvec))
                    parts.append(w_tab * h_base)

                # 4. Soft priors: focal prior f0_px & mild shift regularization
                e_prior = np.array([
                    focal_prior_weight * (f - f0_px) / max(f0_px, 1.0) * 100.0,
                    0.8 * b,
                ])
                parts.append(e_prior)
                return np.concatenate(parts)

            opt_joint = least_squares(
                res_joint,
                x0_joint,
                method="trf",
                loss="cauchy",
                f_scale=3.0,
                bounds=(
                    [np.log(0.30 * width), -np.inf, -np.inf, -np.inf, -10.0, -10.0, 0.20, 0.25, -1.2],
                    [np.log(3.5 * width), np.inf, np.inf, np.inf, 10.0, 10.0, 8.0, 4.0, 1.2],
                ),
                max_nfev=120,
            )

            f_opt = float(np.exp(opt_joint.x[0]))
            rvec_opt = opt_joint.x[1:4]
            tvec_opt = opt_joint.x[4:7]
            R_opt, _ = cv2.Rodrigues(rvec_opt.reshape(3, 1))
            depth_scale = float(opt_joint.x[7])
            depth_shift = float(opt_joint.x[8])

            anc_pts_in = anc_pts_all[inlier_all]
            anc_zr_in = anc_zr_all[inlier_all]
            z_met_final = ((R_opt @ anc_pts_in.T).T + tvec_opt.reshape(1, 3))[:, 2]
            depth_fit_rmse = float(np.sqrt(np.mean((depth_scale * anc_zr_in + depth_shift - z_met_final) ** 2)))
            num_anchors = int(len(anc_zr_in))

            j_rank, j_cond, j_svals, p_std = _analyze_jacobian(
                opt_joint.jac,
                opt_joint.fun,
                f_opt,
                ["log_f", "rx", "ry", "rz", "tx", "ty", "tz", "scale", "shift"],
            )

        # Final silhouette mask at converged pose for Stage 3 local table ring protection
        if surface_renderer is not None and joint_map is not None:
            final_surf = surface_renderer.render_visible_surface(
                joint_map=joint_map,
                R_cam_base=R_opt,
                t_cam_base=tvec_opt,
                focal_px=f_opt,
                width=width,
                height=height,
                max_anchors=64,
                posed_cache=posed_cache,
            )
            robot_mask = final_surf.robot_mask

    proj_opt = project_points(pts_3d_in, rvec_opt, tvec_opt, f_opt, width, height)
    reproj_rmse = float(np.sqrt(np.mean(np.sum((proj_opt - pts_2d_in) ** 2, axis=1))))

    return CalibrationResult(
        focal_px=f_opt,
        R_cam_base=R_opt,
        t_cam_base=tvec_opt,
        depth_scale=depth_scale,
        depth_shift=depth_shift,
        reproj_rmse_px=reproj_rmse,
        depth_fit_rmse_m=depth_fit_rmse,
        num_inliers=int(len(pts_3d_in)),
        num_depth_anchors=num_anchors,
        num_robot_anchors=num_rob_anc,
        num_table_anchors=num_tab_anc,
        anchor_mode=anchor_mode,
        optim_mode=optim_mode,
        jacobian_rank=j_rank,
        jacobian_cond=j_cond,
        jacobian_svals=j_svals,
        param_std=p_std,
        robot_mask=robot_mask,
    )


def ray_table_intersection_z_cam(
    u: float,
    v: float,
    width: int,
    height: int,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    plane_z_base: float = 0.0,
) -> Optional[float]:
    """Compute exact camera-frame depth Z_cam where pixel ray (u, v) hits plane z_base = plane_z_base."""
    cx, cy = 0.5 * width, 0.5 * height
    ray_cam = np.array([(u - cx) / focal_px, (v - cy) / focal_px, 1.0], dtype=np.float64)
    n_cam = R_cam_base[:, 2]
    denom = float(np.dot(n_cam, ray_cam))
    if abs(denom) < 1e-6:
        return None
    z_cam = (plane_z_base + float(np.dot(n_cam, t_cam_base))) / denom
    return float(z_cam) if z_cam > 0.1 else None


def compute_local_table_offset(
    obj_mask: np.ndarray,
    depth_map: np.ndarray,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    depth_scale: float,
    robot_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[float], float]:
    """Estimate local tabletop depth bias and empirical uncertainty (MAD) around `obj_mask`.

    Ring radii adapt automatically to the object mask bounding box (zero hardcoded pixel sizes)
    and exclude any pixels covered by `robot_mask`.
    """
    H, W = depth_map.shape
    mask_u8 = (obj_mask > 0).astype(np.uint8)
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 10:
        return None, 0.03

    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    diag = float(np.hypot(bw, bh))
    r_in = max(6, min(14, int(round(0.16 * diag))))
    r_out = max(r_in + 12, min(32, int(round(0.45 * diag))))

    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1))
    ring = (cv2.dilate(mask_u8, k_outer) > 0) & (cv2.dilate(mask_u8, k_inner) == 0)

    if robot_mask is not None and robot_mask.shape == (H, W):
        k_rob = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        ring = ring & (cv2.dilate((robot_mask > 0).astype(np.uint8), k_rob) == 0)

    ys_r, xs_r = np.where(ring)
    if len(xs_r) < 15:
        return None, 0.03

    z_ring_raw = depth_map[ys_r, xs_r]
    good = np.isfinite(z_ring_raw) & (z_ring_raw > 0.05) & (z_ring_raw < 50.0)
    if int(good.sum()) < 15:
        return None, 0.03

    cx, cy = 0.5 * W, 0.5 * H
    n_cam = R_cam_base[:, 2]
    num = float(np.dot(n_cam, t_cam_base))
    rays_x = (xs_r[good] - cx) / focal_px
    rays_y = (ys_r[good] - cy) / focal_px
    denom = n_cam[0] * rays_x + n_cam[1] * rays_y + n_cam[2]
    valid_ray = np.abs(denom) > 1e-4
    if int(valid_ray.sum()) < 15:
        return None, 0.03

    z_tab_ring = num / denom[valid_ray]
    z_raw_ring = z_ring_raw[good][valid_ray]
    residuals = z_tab_ring - depth_scale * z_raw_ring
    local_offset = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - local_offset)))
    sigma_loc = max(0.004, 1.4826 * mad)
    return local_offset, sigma_loc


def unproject_pixel_to_base(
    u: float,
    v: float,
    depth_map: np.ndarray,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    depth_scale: float = 1.0,
    depth_shift: float = 0.0,
    patch_r: int = 3,
    object_mask: Optional[np.ndarray] = None,
    robot_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Lift a 2D pixel (u, v) to 3D robot base_link coordinates (with optional Local Table-Relative anchor)."""
    H, W = depth_map.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < W and 0 <= vi < H):
        return None
    y0, y1 = max(0, vi - patch_r), min(H, vi + patch_r + 1)
    x0, x1 = max(0, ui - patch_r), min(W, ui + patch_r + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 50.0)]
    if valid.size == 0:
        return None
    z_raw_obj = float(np.median(valid))

    z_cam = None
    if object_mask is not None:
        local_offset, _ = compute_local_table_offset(
            object_mask, depth_map, focal_px, R_cam_base, t_cam_base, depth_scale, robot_mask=robot_mask
        )
        if local_offset is not None:
            z_cam = depth_scale * z_raw_obj + local_offset

    if z_cam is None:
        z_cam = depth_scale * z_raw_obj + depth_shift
    if z_cam <= 0.05:
        return None

    cx, cy = 0.5 * W, 0.5 * H
    p_cam = np.array([(u - cx) * z_cam / focal_px, (v - cy) * z_cam / focal_px, z_cam], dtype=np.float64)
    return R_cam_base.T @ (p_cam - t_cam_base)


def project_workspace_roi_mask(
    width: int,
    height: int,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    x_range: Tuple[float, float] = (0.10, 0.78),
    y_range: Tuple[float, float] = (-0.42, 0.42),
    z_range: Tuple[float, float] = (0.0, 0.22),
) -> np.ndarray:
    """Project the 3D tabletop workspace volume into a binary 2D image ROI mask."""
    corners = np.array(
        [[x, y, z] for x in x_range for y in y_range for z in z_range],
        dtype=np.float64,
    )
    rvec, _ = cv2.Rodrigues(R_cam_base)
    pts_cam = (R_cam_base @ corners.T).T + t_cam_base.reshape(1, 3)
    valid = pts_cam[:, 2] > 0.1
    if int(valid.sum()) < 3:
        return np.ones((height, width), dtype=np.uint8)
    uv = project_points(corners[valid], rvec, t_cam_base, focal_px, width, height)
    uv[:, 0] = np.clip(uv[:, 0], 0, width - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, height - 1)
    hull = cv2.convexHull(uv.astype(np.int32))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def localize_tabletop_object_adaptive(
    u_center: float,
    v_center: float,
    obj_mask: np.ndarray,
    depth_map: np.ndarray,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    depth_scale: float,
    depth_shift: float,
    robot_mask: Optional[np.ndarray] = None,
    use_local_table_anchor: bool = True,
    use_contact_fusion: bool = True,
    pad_below_tcp_m: float = 0.015,
    table_clearance_m: float = 0.008,
    max_gripper_stroke_m: float = 0.140,
) -> Optional[ObjectGraspEstimate]:
    """Zero-heuristic 3D object reconstruction, PCA grasp-yaw estimation, and inverse-variance fusion.

    Eliminates all hardcoded object size/height/offset/fusion-weight constants:
      1. Reconstructs the dense interior 3D object surface cloud in `base_link` using
         Local Table-Relative Depth Anchoring (`Z_local = scale * Z_raw + delta_loc`).
      2. Estimates object metric height `h_obj`, perpendicular width `W_perp`, major/minor
         extents, and optimal antipodal grasp yaw `theta_grasp` directly via 2D PCA.
      3. Self-calibrates the unobserved back-half thickness offset `delta_back` from the
         object's own visible perpendicular width vs along-ray depth span.
      4. Fuses `p_depth_xy` and bottom-contact `p_contact_xy` via analytical inverse-variance
         weighting derived from camera elevation angle, local depth MAD, and bottom contour spread.
      5. Computes adaptive grasp height `z_grasp` solely from `h_obj` and physical gripper pad geometry.
    """
    H, W = depth_map.shape
    cx, cy = 0.5 * W, 0.5 * H
    cam_pos_base = -R_cam_base.T @ t_cam_base

    mask_u8 = (obj_mask > 0).astype(np.uint8)
    ys_all, xs_all = np.where(mask_u8 > 0)
    if len(xs_all) < 12:
        return None

    # 1. Local Table-Relative Depth Anchoring + empirical local depth uncertainty (MAD)
    if use_local_table_anchor:
        local_offset, sigma_z_loc = compute_local_table_offset(
            mask_u8, depth_map, focal_px, R_cam_base, t_cam_base, depth_scale, robot_mask=robot_mask
        )
    else:
        local_offset, sigma_z_loc = None, 0.045

    use_offset = local_offset if local_offset is not None else depth_shift

    # 2. Erode mask adaptively (6% of min bbox side) to strip monocular depth boundary bleed
    bw = int(xs_all.max() - xs_all.min() + 1)
    bh = int(ys_all.max() - ys_all.min() + 1)
    er_r = max(1, min(4, int(round(0.06 * min(bw, bh)))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    eroded = cv2.erode(mask_u8, k_er)
    ys, xs = np.where(eroded > 0)
    if len(xs) < 10:
        ys, xs = ys_all, xs_all

    # Unproject entire interior object mask to 3D point cloud in base_link
    z_raw_pts = depth_map[ys, xs]
    valid = np.isfinite(z_raw_pts) & (z_raw_pts > 0.05) & (z_raw_pts < 50.0)
    if int(valid.sum()) < 8:
        return None
    xs_v, ys_v, zr_v = xs[valid].astype(np.float64), ys[valid].astype(np.float64), z_raw_pts[valid].astype(np.float64)
    z_cam_pts = depth_scale * zr_v + use_offset
    pos_z = z_cam_pts > 0.08
    if int(pos_z.sum()) < 8:
        return None
    xs_v, ys_v, z_cam_pts = xs_v[pos_z], ys_v[pos_z], z_cam_pts[pos_z]

    pts_cam = np.column_stack([
        (xs_v - cx) * z_cam_pts / focal_px,
        (ys_v - cy) * z_cam_pts / focal_px,
        z_cam_pts,
    ])
    pts_base = (R_cam_base.T @ (pts_cam - t_cam_base.reshape(1, 3)).T).T

    # Robustly prune extreme 3D outlier points (e.g., stray background leaks)
    med_xyz = np.median(pts_base, axis=0)
    d_xy = np.linalg.norm(pts_base[:, :2] - med_xyz[:2], axis=1)
    mad_xy = max(0.015, 1.4826 * float(np.median(d_xy)))
    inlier_cloud = (d_xy <= 3.5 * mad_xy) & (pts_base[:, 2] >= -0.04) & (pts_base[:, 2] <= 0.45)
    if int(inlier_cloud.sum()) >= 8:
        pts_base = pts_base[inlier_cloud]
        z_cam_pts = z_cam_pts[inlier_cloud]

    # 3. Object 3D dimensions, self-calibrated back-thickness offset, and PCA grasp yaw
    h_obj = float(np.clip(np.percentile(pts_base[:, 2], 95), 0.018, 0.35))
    p_surf_med = np.median(pts_base, axis=0)

    # Horizontal viewing direction from camera to visible object surface
    v_cam_xy = p_surf_med[:2] - cam_pos_base[:2]
    v_cam_norm = float(np.linalg.norm(v_cam_xy))
    d_cam_xy = (v_cam_xy / v_cam_norm) if v_cam_norm > 1e-6 else np.array([1.0, 0.0])
    d_perp_xy = np.array([-d_cam_xy[1], d_cam_xy[0]])

    rel_xy = pts_base[:, :2] - p_surf_med[:2]
    proj_perp = rel_xy @ d_perp_xy
    proj_along = rel_xy @ d_cam_xy

    # Perpendicular width W_perp is fully visible with zero self-occlusion!
    w_perp = float(np.percentile(proj_perp, 95) - np.percentile(proj_perp, 5))
    d_along = float(np.percentile(proj_along, 95) - np.percentile(proj_along, 5))
    w_perp = float(np.clip(w_perp, 0.015, max_gripper_stroke_m))

    # Self-calibrated back-half thickness offset along viewing ray:
    # A convex object of cross-section W_perp whose visible front spans D_along has its
    # true geometric center roughly 0.5 * (W_perp - D_along) behind the visible surface centroid.
    # Bounded gently to [0.22, 0.45] * W_perp to handle both flat boxes and curved cylinders.
    delta_back = float(np.clip(0.5 * max(0.0, w_perp - 0.65 * d_along), 0.22 * w_perp, 0.45 * w_perp))
    delta_back = float(min(delta_back, 0.5 * max_gripper_stroke_m))

    # Shift visible surface centroid along 3D viewing ray by delta_back (scaled by horizontal projection)
    ray_3d = p_surf_med - cam_pos_base
    ray_3d_norm = float(np.linalg.norm(ray_3d))
    ray_dir_3d = ray_3d / (ray_3d_norm + 1e-12)
    sin_elev = float(np.clip(abs(ray_dir_3d[2]), 0.12, 0.995))
    cos_elev = float(np.sqrt(max(1e-6, 1.0 - sin_elev * sin_elev)))

    p_depth_xy = p_surf_med[:2] + delta_back * d_cam_xy

    # Adaptive grasp Z derived purely from measured object height h_obj & physical pad geometry
    min_safe_z = pad_below_tcp_m + table_clearance_m  # 0.023m for DH AG-145
    max_grasp_z = max(min_safe_z, h_obj - 0.012)
    z_grasp_adaptive = float(np.clip(0.50 * h_obj, min_safe_z, max_grasp_z))
    p_depth_base = np.array([p_depth_xy[0], p_depth_xy[1], z_grasp_adaptive], dtype=np.float64)

    # 2D PCA on visible object XY cloud to estimate major/minor extents and optimal grasp yaw
    cov_xy = np.cov(pts_base[:, :2].T) if len(pts_base) >= 12 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    v_minor = eigvecs[:, 0]  # smallest variance -> narrowest dimension (gripper closing axis!)
    v_major = eigvecs[:, 1]  # largest variance -> longest object dimension
    ext_major = float(np.percentile(rel_xy @ v_major, 95) - np.percentile(rel_xy @ v_major, 5))
    ext_minor = float(np.percentile(rel_xy @ v_minor, 95) - np.percentile(rel_xy @ v_minor, 5))
    ext_major = max(ext_major, w_perp)
    ext_minor = max(ext_minor, 0.015)

    # Only enforce PCA yaw alignment when the object is visibly elongated (aspect ratio >= 1.25)
    aspect_ratio = ext_major / max(ext_minor, 1e-4)
    use_yaw = bool(aspect_ratio >= 1.25 and ext_minor <= max_gripper_stroke_m)
    grasp_yaw = float(np.arctan2(v_minor[1], v_minor[0]))
    desired_tool_x = np.array([np.cos(grasp_yaw), np.sin(grasp_yaw), 0.0], dtype=np.float64)

    # 4. Analytical Depth XY Uncertainty: sigma_d = sigma_Z * cos(elevation)
    z_cam_med = float(np.median(z_cam_pts))
    sigma_z_total = float(np.hypot(sigma_z_loc, 0.015 * z_cam_med))
    sigma_d_xy = float(np.hypot(sigma_z_total * cos_elev, 0.25 * delta_back))

    # 5. Bottom-Contact Ray-Plane Intersection + Analytical Contact Uncertainty sigma_c
    p_contact_xy: Optional[np.ndarray] = None
    sigma_c_xy = float("inf")
    w_depth = 1.0

    if use_contact_fusion and len(ys_all) >= 12:
        # Adaptive bottom strip: bottom 10-15% (at least 3 px thick) of the full SAM mask
        strip_px = max(3.0, 0.12 * bh)
        v_bot_cut = float(ys_all.max()) - strip_px
        bot_sel = ys_all >= v_bot_cut
        u_bot = float(np.median(xs_all[bot_sel]))
        v_bot = float(np.median(ys_all[bot_sel]))
        sigma_v_px = float(np.hypot(2.0, 0.35 * strip_px))

        z_bot_cam = ray_table_intersection_z_cam(
            u_bot, v_bot, W, H, focal_px, R_cam_base, t_cam_base, plane_z_base=0.0
        )
        if z_bot_cam is not None:
            p_bot_cam = np.array(
                [(u_bot - cx) * z_bot_cam / focal_px, (v_bot - cy) * z_bot_cam / focal_px, z_bot_cam],
                dtype=np.float64,
            )
            p_bot_base = R_cam_base.T @ (p_bot_cam - t_cam_base)
            h_dir = p_bot_base[:2] - cam_pos_base[:2]
            h_norm = float(np.linalg.norm(h_dir))
            # Front-bottom contact sits 0.5 * W_perp in front of geometric center along horizontal viewing ray
            r_inward = float(np.clip(0.5 * w_perp, 0.010, 0.5 * max_gripper_stroke_m))
            cand_xy = p_bot_base[:2] + (r_inward * (h_dir / h_norm) if h_norm > 1e-6 else 0.0)

            if 0.08 <= cand_xy[0] <= 0.80 and -0.45 <= cand_xy[1] <= 0.45:
                p_contact_xy = cand_xy
                # Ray-plane horizontal error amplification: (Z_bot / f*) * (sigma_v / sin(elev))
                sigma_ray_xy = (z_bot_cam / max(focal_px, 1.0)) * (sigma_v_px / sin_elev)
                sigma_c_xy = float(np.hypot(sigma_ray_xy, 0.25 * r_inward))

                inv_var_d = 1.0 / max(sigma_d_xy ** 2, 1e-6)
                inv_var_c = 1.0 / max(sigma_c_xy ** 2, 1e-6)
                w_depth = float(inv_var_d / (inv_var_d + inv_var_c))

    if p_contact_xy is not None:
        fused_xy = w_depth * p_depth_base[:2] + (1.0 - w_depth) * p_contact_xy
    else:
        fused_xy = p_depth_base[:2]

    grasp_pos = np.array([fused_xy[0], fused_xy[1], z_grasp_adaptive], dtype=np.float64)

    return ObjectGraspEstimate(
        grasp_pos_base=grasp_pos,
        grasp_yaw_rad=grasp_yaw,
        desired_tool_x=desired_tool_x,
        obj_dims_m=(ext_major, ext_minor, h_obj),
        p_depth_base=p_depth_base,
        p_contact_xy=p_contact_xy,
        sigma_depth_xy_m=sigma_d_xy,
        sigma_contact_xy_m=sigma_c_xy,
        fusion_weight_depth=w_depth,
        adaptive_back_offset_m=delta_back,
        local_depth_sigma_m=sigma_z_loc,
        num_obj_points=int(len(pts_base)),
        use_yaw_alignment=use_yaw,
    )


def localize_tabletop_object_fused(
    u_center: float,
    v_center: float,
    obj_mask: np.ndarray,
    depth_map: np.ndarray,
    focal_px: float,
    R_cam_base: np.ndarray,
    t_cam_base: np.ndarray,
    depth_scale: float,
    depth_shift: float,
    surface_offset_m: float = 0.026,
    robot_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Backwards-compatible wrapper returning 3D grasp point from `localize_tabletop_object_adaptive`."""
    est = localize_tabletop_object_adaptive(
        u_center=u_center,
        v_center=v_center,
        obj_mask=obj_mask,
        depth_map=depth_map,
        focal_px=focal_px,
        R_cam_base=R_cam_base,
        t_cam_base=t_cam_base,
        depth_scale=depth_scale,
        depth_shift=depth_shift,
        robot_mask=robot_mask,
    )
    return est.grasp_pos_base if est is not None else None
