"""WSL2 FastAPI inference server for uncalibrated DepthPro2 + Robot-Anchored Calibration.

Receives raw RGB images + robot joint state from Windows Isaac Sim (localhost HTTP),
runs DepthPro2 + DepthPro2-focal (f_px=None), and performs Robot-Anchored Joint
Intrinsic-Extrinsic-Metric Alignment to localize target objects in robot base_link frame.
"""

import argparse
import base64
import io
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
from perception.fr3_kinematics import FR3DH145Kinematics
from perception.open_vocab_detector import OpenVocabSegmenter
from perception.robot_anchored_calibrator import (
    calibrate_from_robot_and_depth,
    localize_tabletop_object_adaptive,
    project_points,
    project_workspace_roi_mask,
    unproject_pixel_to_base,
)
from perception.robot_keypoint_net import load_keypoint_detector
from perception.robot_surface_renderer import RobotSurfaceRenderer


app = FastAPI(title="ZeroShot-Picking DepthPro2 + Robot-Anchored Server")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

STATE: dict = {
    "model": None,
    "transform": None,
    "model_name": None,
    "device": None,
    "kinematics": None,
    "surface_renderer": None,
    "kp_model": None,
    "kp_names": None,
    "kp_input_hw": None,
    "open_vocab": None,
    "out_dir": ROOT / "outputs" / "server",
}


def load_depthpro2(model_name: str, kp_ckpt: Optional[str] = None, use_open_vocab: bool = True) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DepthPro2 server.")
    device = torch.device("cuda")
    precision = torch.bfloat16

    t0 = time.perf_counter()
    print(f"[Server] Loading {model_name} + apple/DepthPro2-focal ({precision}) on {torch.cuda.get_device_name(0)}...")
    model = DepthPro2.from_pretrained(model_name, precision=precision)
    focal_weights = hf_hub_download("apple/DepthPro2-focal", "model.safetensors")
    model.fov = FOVEstimator(precision)
    model.fov.load_state_dict(load_file(focal_weights))
    model = model.to(device).eval()

    STATE["model"] = model
    STATE["transform"] = partial(to_normalized_tensor, device=device)
    STATE["model_name"] = model_name
    STATE["device"] = device
    STATE["kinematics"] = FR3DH145Kinematics()
    STATE["surface_renderer"] = RobotSurfaceRenderer(kinematics=STATE["kinematics"])
    STATE["out_dir"].mkdir(parents=True, exist_ok=True)

    if kp_ckpt and Path(kp_ckpt).exists():
        kp_model, kp_names, kp_hw = load_keypoint_detector(kp_ckpt, device)
        STATE["kp_model"] = kp_model
        STATE["kp_names"] = kp_names
        STATE["kp_input_hw"] = kp_hw
        print(f"[Server] Loaded pure-RGB RobotKeypointNet from {kp_ckpt} ({len(kp_names)} keypoints)")

    if use_open_vocab:
        STATE["open_vocab"] = OpenVocabSegmenter(device=device)

    print(f"[Server] Ready in {time.perf_counter() - t0:.2f}s (FR3+DH145 URDF kinematics loaded)")


def predict_robot_keypoints_rgb(rgb: np.ndarray, vis_thresh: float = 0.45) -> tuple[dict, float]:
    """Run RobotKeypointNet on a single RGB image (H, W, 3) uint8."""
    H, W = rgb.shape[:2]
    in_h, in_w = STATE["kp_input_hw"]
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(STATE["device"])

    with torch.inference_mode():
        t0 = time.perf_counter()
        coords_norm, vis_logits, _ = STATE["kp_model"](x)
        torch.cuda.synchronize()
        kp_ms = (time.perf_counter() - t0) * 1000.0

    coords = coords_norm[0].cpu().numpy()
    vis_prob = torch.sigmoid(vis_logits[0]).cpu().numpy()
    kp_map = {}
    for name, (xn, yn), vp in zip(STATE["kp_names"], coords, vis_prob):
        if vp >= vis_thresh:
            kp_map[name] = [float(xn * W), float(yn * H)]
    return kp_map, kp_ms


def detect_target_object_mask_rgb(
    rgb: np.ndarray,
    target_name: str,
    roi_mask: Optional[np.ndarray] = None,
    depth_raw: Optional[np.ndarray] = None,
    calib=None,
) -> Optional[tuple[float, float, np.ndarray]]:
    """Pure-RGB target object 2D centroid + binary mask filtered by 3D tabletop workspace."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if target_name == "red_cube":
        m1 = cv2.inRange(hsv, np.array([0, 75, 60]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 75, 60]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif target_name == "green_box":
        mask = cv2.inRange(hsv, np.array([40, 65, 55]), np.array([85, 255, 255]))
    elif target_name == "blue_can":
        mask = cv2.inRange(hsv, np.array([98, 90, 60]), np.array([135, 255, 255]))
    else:
        return None

    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, (roi_mask > 0).astype(np.uint8) * 255)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None

    # Sort candidate components by pixel area descending; pick the largest one physically ON the tabletop in 3D!
    cand_ids = [lbl for lbl in range(1, num_labels) if stats[lbl, cv2.CC_STAT_AREA] >= 40]
    cand_ids.sort(key=lambda lbl: stats[lbl, cv2.CC_STAT_AREA], reverse=True)
    if not cand_ids:
        return None

    if depth_raw is not None and calib is not None:
        for lbl in cand_ids:
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            p3d = unproject_pixel_to_base(
                cx, cy, depth_raw,
                calib.focal_px, calib.R_cam_base, calib.t_cam_base,
                depth_scale=calib.depth_scale, depth_shift=calib.depth_shift,
            )
            if p3d is not None:
                # Reject background floor tiles (z_base ~ -0.75m, far outside table XY)
                if 0.12 <= p3d[0] <= 0.72 and -0.38 <= p3d[1] <= 0.38 and -0.15 <= p3d[2] <= 0.25:
                    obj_mask = (labels == lbl).astype(np.uint8)
                    return cx, cy, obj_mask

    best_lbl = cand_ids[0]
    cx, cy = centroids[best_lbl]
    obj_mask = (labels == best_lbl).astype(np.uint8)
    return float(cx), float(cy), obj_mask


def _rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    R_diff = R_est @ R_gt.T
    cos_val = np.clip(0.5 * (np.trace(R_diff) - 1.0), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": STATE["model_name"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.post("/infer")
async def infer(
    image: UploadFile = File(...),
    metadata: Optional[str] = Form(default=None),
    return_depth_b64: bool = Form(default=False),
) -> dict:
    raw_bytes = await image.read()
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    rgb = np.array(pil_img, copy=True)
    H, W = rgb.shape[:2]

    meta = json.loads(metadata) if metadata else {}

    tensor_img = STATE["transform"](rgb)
    with torch.inference_mode():
        t0 = time.perf_counter()
        result = STATE["model"].infer(tensor_img, f_px=None)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    depth_raw = result["depth"].detach().float().cpu().numpy()
    f0_px = float(result["focallength_px"].item())

    finite_mask = np.isfinite(depth_raw) & (depth_raw > 0.05) & (depth_raw < 50.0)
    if finite_mask.any():
        d_min = float(depth_raw[finite_mask].min())
        d_med = float(np.median(depth_raw[finite_mask]))
        d_max = float(depth_raw[finite_mask].max())
    else:
        d_min = d_med = d_max = float("nan")

    response: dict = {
        "model": STATE["model_name"],
        "image_width": W,
        "image_height": H,
        "raw_focal_px": f0_px,
        "depth_raw_median_m": d_med,
        "inference_ms": elapsed_ms,
    }

    gt_f = meta.get("gt_focal_px")
    if gt_f is not None and gt_f > 0:
        response["gt_focal_px"] = float(gt_f)
        response["raw_focal_err_pct"] = abs(f0_px - float(gt_f)) / float(gt_f) * 100.0

    # --- Robot-Anchored Joint Calibration & 3D Object Localization ---
    calib = None
    reproj_pts = None
    obs_pts_2d = None
    joint_map = meta.get("joint_map")
    kp_2d_map = meta.get("robot_keypoints_2d")
    kp_source = "oracle"

    if (not kp_2d_map) and STATE["kp_model"] is not None:
        kp_2d_map, kp_ms = predict_robot_keypoints_rgb(rgb)
        kp_source = "rgb_detector"
        response["kp_infer_ms"] = kp_ms

    response["kp_source"] = kp_source

    if joint_map and kp_2d_map:
        kp_3d_map = STATE["kinematics"].get_keypoints_base(joint_map)
        names = [k for k in kp_2d_map.keys() if k in kp_3d_map]
        if len(names) >= 4:
            pts_3d = np.array([kp_3d_map[k] for k in names], dtype=np.float64)
            pts_2d = np.array([kp_2d_map[k] for k in names], dtype=np.float64)
            obs_pts_2d = pts_2d

            calib = calibrate_from_robot_and_depth(
                pts_3d_base=pts_3d,
                pts_2d_px=pts_2d,
                depth_raw=depth_raw,
                f0_px=f0_px,
                width=W,
                height=H,
                kp_names=names,
                use_table_plane_anchor=bool(meta.get("use_table_plane_anchor", True)),
                use_robot_depth_anchor=bool(meta.get("use_robot_depth_anchor", True)),
                use_mesh_surface=bool(meta.get("use_mesh_surface", True)),
                surface_renderer=STATE["surface_renderer"],
                joint_map=joint_map,
                optim_mode=str(meta.get("optim_mode", "coupled")),
            )
            rvec_est, _ = cv2.Rodrigues(calib.R_cam_base)
            reproj_pts = project_points(pts_3d, rvec_est, calib.t_cam_base, calib.focal_px, W, H)

            response["refined_focal_px"] = calib.focal_px
            response["depth_scale"] = calib.depth_scale
            response["depth_shift"] = calib.depth_shift
            response["reproj_rmse_px"] = calib.reproj_rmse_px
            response["depth_fit_rmse_cm"] = calib.depth_fit_rmse_m * 100.0
            response["num_robot_kps"] = len(names)
            response["anchor_mode"] = calib.anchor_mode
            response["optim_mode"] = calib.optim_mode
            response["num_robot_anchors"] = calib.num_robot_anchors
            response["num_table_anchors"] = calib.num_table_anchors
            response["jacobian_rank"] = calib.jacobian_rank
            response["jacobian_cond"] = calib.jacobian_cond

            if gt_f is not None and gt_f > 0:
                response["refined_focal_err_pct"] = abs(calib.focal_px - float(gt_f)) / float(gt_f) * 100.0

            # Evaluate extrinsic error if GT camera pose (in base_link frame) is provided
            if "gt_R_cam_base" in meta and "gt_t_cam_base" in meta:
                R_gt = np.array(meta["gt_R_cam_base"], dtype=np.float64)
                t_gt = np.array(meta["gt_t_cam_base"], dtype=np.float64)
                cam_pos_est = -calib.R_cam_base.T @ calib.t_cam_base
                cam_pos_gt = -R_gt.T @ t_gt
                response["cam_pos_err_cm"] = float(np.linalg.norm(cam_pos_est - cam_pos_gt) * 100.0)
                response["cam_rot_err_deg"] = _rotation_error_deg(calib.R_cam_base, R_gt)

            # Evaluate 3D object localization: Raw DepthPro2 vs Robot-Anchored DepthPro2
            obj_2d = meta.get("object_pixels_2d", {})
            obj_gt = meta.get("gt_objects_base", {})
            obj_results = {}
            raw_errs_cm = []
            aligned_errs_cm = []

            for obj_name, uv in obj_2d.items():
                u, v = float(uv[0]), float(uv[1])
                p_aligned = unproject_pixel_to_base(
                    u, v, depth_raw,
                    calib.focal_px, calib.R_cam_base, calib.t_cam_base,
                    depth_scale=calib.depth_scale, depth_shift=calib.depth_shift,
                )
                # Raw baseline: uses uncalibrated DepthPro2 depth (scale=1, shift=0) & raw f0
                p_raw = unproject_pixel_to_base(
                    u, v, depth_raw,
                    f0_px, calib.R_cam_base, calib.t_cam_base,
                    depth_scale=1.0, depth_shift=0.0,
                )
                entry: dict = {}
                if p_aligned is not None:
                    entry["est_pos_base"] = [round(float(x), 4) for x in p_aligned]
                if obj_name in obj_gt:
                    p_gt = np.array(obj_gt[obj_name], dtype=np.float64)
                    entry["gt_pos_base"] = [round(float(x), 4) for x in p_gt]
                    if p_aligned is not None:
                        err_a = float(np.linalg.norm(p_aligned - p_gt) * 100.0)
                        entry["aligned_err_cm"] = round(err_a, 2)
                        aligned_errs_cm.append(err_a)
                    if p_raw is not None:
                        err_r = float(np.linalg.norm(p_raw - p_gt) * 100.0)
                        entry["raw_err_cm"] = round(err_r, 2)
                        raw_errs_cm.append(err_r)
                obj_results[obj_name] = entry

            response["objects"] = obj_results
            if aligned_errs_cm:
                response["mean_obj_err_aligned_cm"] = float(np.mean(aligned_errs_cm))
            if raw_errs_cm:
                response["mean_obj_err_raw_cm"] = float(np.mean(raw_errs_cm))

    # --- Visualization (auto-scaled aligned depth + robot keypoint reprojection) ---
    if calib is not None:
        depth_vis = calib.depth_scale * depth_raw + calib.depth_shift
        depth_label = f"Aligned Metric Depth (scale={calib.depth_scale:.2f}, shift={calib.depth_shift:+.2f}m)"
    else:
        depth_vis = depth_raw
        depth_label = "Raw DepthPro2 Depth (m)"

    valid_vis = depth_vis[np.isfinite(depth_vis) & (depth_vis > 0.05) & (depth_vis < 25.0)]
    if valid_vis.size > 10:
        vmin = float(np.percentile(valid_vis, 3))
        vmax = float(np.percentile(valid_vis, 97))
        if vmax <= vmin + 1e-3:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.2, 3.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].imshow(rgb)
    if obs_pts_2d is not None:
        axes[0].scatter(obs_pts_2d[:, 0], obs_pts_2d[:, 1], c="lime", s=28, label="Obs robot KPs", edgecolors="black", linewidths=0.5)
    if reproj_pts is not None:
        axes[0].scatter(reproj_pts[:, 0], reproj_pts[:, 1], c="red", marker="x", s=36, label="Reproj KPs")
        axes[0].legend(loc="upper right", fontsize=8)
    title_l = f"Isaac Sim RGB ({W}x{H})"
    if gt_f is not None:
        title_l += f" | GT f={gt_f:.1f}px"
    if calib is not None:
        title_l += f"\nEst f*={calib.focal_px:.1f}px | Reproj={calib.reproj_rmse_px:.2f}px"
    axes[0].set_title(title_l, fontsize=10)
    axes[0].axis("off")

    im = axes[1].imshow(np.where(np.isfinite(depth_vis), depth_vis, np.nan), cmap="turbo", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=axes[1], label="Depth (m)")
    title_r = f"{STATE['model_name']} ({elapsed_ms:.1f}ms)\n{depth_label}"
    if "mean_obj_err_aligned_cm" in response and "mean_obj_err_raw_cm" in response:
        title_r += f"\nObj 3D err: Raw {response['mean_obj_err_raw_cm']:.1f}cm -> Ours {response['mean_obj_err_aligned_cm']:.1f}cm"
    axes[1].set_title(title_r, fontsize=10)
    axes[1].axis("off")

    fig.tight_layout()
    view_idx = meta.get("view_idx")
    latest_path = STATE["out_dir"] / "latest_infer.png"
    fig.savefig(latest_path, dpi=140)
    if view_idx is not None:
        fig.savefig(STATE["out_dir"] / f"view_{int(view_idx):02d}.png", dpi=140)
    plt.close(fig)
    response["vis_path"] = str(latest_path)

    if return_depth_b64:
        buf = io.BytesIO()
        np.savez_compressed(buf, depth=depth_raw.astype(np.float32))
        response["depth_npz_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")

    return response


@app.post("/plan_pick")
async def plan_pick(
    image: UploadFile = File(...),
    metadata: Optional[str] = Form(default=None),
) -> dict:
    """100% Pure-RGB Uncalibrated Single-Image Pick Planner.

    Inputs: single RGB image + current FR3 joint_map + target_object name.
    Outputs: calibrated 3D grasp pose in base_link frame + 6-DoF IK joint targets
             (q_pregrasp, q_grasp, q_lift) ready to execute in Isaac Sim.
    """
    raw_bytes = await image.read()
    rgb = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), copy=True)
    H, W = rgb.shape[:2]
    meta = json.loads(metadata) if metadata else {}

    joint_map = meta.get("joint_map")
    target_name = meta.get("target_object", "red_cube")
    if not joint_map:
        return {"ok": False, "error": "joint_map is required"}
    if STATE["kp_model"] is None:
        return {"ok": False, "error": "RobotKeypointNet not loaded (start server with --kp-ckpt)"}

    # 1. Pure-RGB robot keypoint detection
    kp_2d_map, kp_ms = predict_robot_keypoints_rgb(rgb)
    kp_3d_map = STATE["kinematics"].get_keypoints_base(joint_map)
    names = [k for k in kp_2d_map.keys() if k in kp_3d_map]
    if len(names) < 4:
        return {"ok": False, "error": f"Too few detected robot keypoints ({len(names)})"}

    # 2. Uncalibrated DepthPro2 (f_px=None)
    tensor_img = STATE["transform"](rgb)
    with torch.inference_mode():
        t0 = time.perf_counter()
        result = STATE["model"].infer(tensor_img, f_px=None)
        torch.cuda.synchronize()
        depth_ms = (time.perf_counter() - t0) * 1000.0

    depth_raw = result["depth"].detach().float().cpu().numpy()
    f0_px = float(result["focallength_px"].item())

    # 3. Robot-Anchored Iterative Mesh-Surface + Table-Plane Coupled 2D-3D BA
    f0_init = float(f0_px) * (1.0 + float(meta.get("focal_perturb_ratio", 0.0)))
    pts_3d = np.array([kp_3d_map[k] for k in names], dtype=np.float64)
    pts_2d = np.array([kp_2d_map[k] for k in names], dtype=np.float64)
    calib = calibrate_from_robot_and_depth(
        pts_3d_base=pts_3d,
        pts_2d_px=pts_2d,
        depth_raw=depth_raw,
        f0_px=f0_init,
        width=W,
        height=H,
        kp_names=names,
        use_table_plane_anchor=bool(meta.get("use_table_plane_anchor", True)),
        use_robot_depth_anchor=bool(meta.get("use_robot_depth_anchor", True)),
        use_mesh_surface=bool(meta.get("use_mesh_surface", True)),
        surface_renderer=STATE["surface_renderer"],
        joint_map=joint_map,
        optim_mode=str(meta.get("optim_mode", "coupled")),
    )

    # 4. Open-Vocabulary (GroundingDINO + SAM) target detection filtered by 3D tabletop workspace
    roi_mask = project_workspace_roi_mask(W, H, calib.focal_px, calib.R_cam_base, calib.t_cam_base)
    det_backend = "open_vocab"
    det_score = 1.0
    det_ms = 0.0
    seg_ms = 0.0
    det_box = None

    if STATE["open_vocab"] is not None:
        def _in_tabletop_3d(cx: float, cy: float, _box: np.ndarray) -> bool:
            p3d = unproject_pixel_to_base(
                cx, cy, depth_raw,
                calib.focal_px, calib.R_cam_base, calib.t_cam_base,
                depth_scale=calib.depth_scale, depth_shift=calib.depth_shift,
            )
            if p3d is None:
                return False
            return bool(0.12 <= p3d[0] <= 0.72 and -0.38 <= p3d[1] <= 0.38 and -0.15 <= p3d[2] <= 0.35)

        ov_det = STATE["open_vocab"].detect_and_segment(
            rgb, target_name, candidate_filter_fn=_in_tabletop_3d
        )
        if ov_det is not None:
            u_obj, v_obj = ov_det.centroid_uv
            obj_mask = ov_det.mask
            det_score = ov_det.score
            det_ms = ov_det.detect_ms
            seg_ms = ov_det.seg_ms
            det_box = ov_det.box_xyxy
        else:
            # Fallback to HSV only if OpenVocab misses
            det_backend = "hsv_fallback"
            obj_det = detect_target_object_mask_rgb(rgb, target_name, roi_mask=roi_mask, depth_raw=depth_raw, calib=calib)
            if obj_det is None:
                return {"ok": False, "error": f"Target '{target_name}' not detected on tabletop"}
            u_obj, v_obj, obj_mask = obj_det
    else:
        det_backend = "hsv"
        obj_det = detect_target_object_mask_rgb(rgb, target_name, roi_mask=roi_mask, depth_raw=depth_raw, calib=calib)
        if obj_det is None:
            return {"ok": False, "error": f"Target '{target_name}' not detected inside tabletop ROI"}
        u_obj, v_obj, obj_mask = obj_det

    # 5. Zero-Heuristic Point-Cloud PCA Object & Grasp-Yaw Estimation + Inverse-Variance Fusion
    obj_est = localize_tabletop_object_adaptive(
        u_obj, v_obj, obj_mask, depth_raw,
        calib.focal_px, calib.R_cam_base, calib.t_cam_base,
        depth_scale=calib.depth_scale, depth_shift=calib.depth_shift,
        robot_mask=calib.robot_mask,
        use_local_table_anchor=bool(meta.get("use_local_table_anchor", True)),
        use_contact_fusion=bool(meta.get("use_contact_fusion", True)),
    )
    if obj_est is None:
        return {"ok": False, "error": "Failed to localize target object in 3D"}

    p_grasp = obj_est.grasp_pos_base.copy()

    # Also compute ablation baselines on the EXACT SAME RGB frame for paper reporting!
    p_raw_baseline = unproject_pixel_to_base(
        u_obj, v_obj, depth_raw,
        f0_px, calib.R_cam_base, calib.t_cam_base,
        depth_scale=1.0, depth_shift=0.0,
    )
    p_robot_only = unproject_pixel_to_base(
        u_obj, v_obj, depth_raw,
        calib.focal_px, calib.R_cam_base, calib.t_cam_base,
        depth_scale=calib.depth_scale, depth_shift=calib.depth_shift,
    )

    p_pregrasp = p_grasp.copy()
    p_pregrasp[2] = p_grasp[2] + 0.14
    p_lift = p_grasp.copy()
    p_lift[2] = p_grasp[2] + 0.20

    # 6. Solve 6-DoF top-down IK with adaptive PCA grasp-yaw alignment (when object is elongated)
    allow_yaw = bool(meta.get("use_yaw_alignment", True))
    tool_x_des = obj_est.desired_tool_x if (allow_yaw and obj_est.use_yaw_alignment) else None
    q_pre, err_pre, _ = STATE["kinematics"].solve_ik_topdown(p_pregrasp, q_seed=joint_map, desired_tool_x=tool_x_des)
    q_grp, err_grp, _ = STATE["kinematics"].solve_ik_topdown(p_grasp, q_seed=q_pre, desired_tool_x=tool_x_des)
    q_lft, err_lft, _ = STATE["kinematics"].solve_ik_topdown(p_lift, q_seed=q_grp, desired_tool_x=tool_x_des)

    # Save debug visualization showing detected robot KPs + target grasp pixel
    rvec_est, _ = cv2.Rodrigues(calib.R_cam_base)
    reproj_pts = project_points(pts_3d, rvec_est, calib.t_cam_base, calib.focal_px, W, H)
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.imshow(rgb)
    ax.scatter(pts_2d[:, 0], pts_2d[:, 1], c="lime", s=26, label="RGB Robot KPs")
    ax.scatter(reproj_pts[:, 0], reproj_pts[:, 1], c="red", marker="x", s=34, label="Calib Reproj")
    ax.scatter([u_obj], [v_obj], c="yellow", marker="*", s=160, edgecolors="black", label=f"Target: {target_name}")
    ax.set_title(
        f"100% RGB-Only Pick Plan ({target_name}) | f*={calib.focal_px:.1f}px ({calib.anchor_mode})\n"
        f"Grasp XYZ=[{p_grasp[0]:.3f}, {p_grasp[1]:.3f}, {p_grasp[2]:.3f}]m | w_d={obj_est.fusion_weight_depth:.2f} | IK={err_grp*1000:.1f}mm"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    vis_path = STATE["out_dir"] / "latest_pick_plan.png"
    fig.savefig(vis_path, dpi=140)
    plt.close(fig)

    resp = {
        "ok": True,
        "target_object": target_name,
        "det_backend": det_backend,
        "det_score": float(det_score),
        "det_ms": float(det_ms),
        "seg_ms": float(seg_ms),
        "target_pixel_uv": [u_obj, v_obj],
        "raw_focal_px": f0_px,
        "est_focal_px": calib.focal_px,
        "reproj_rmse_px": calib.reproj_rmse_px,
        "depth_scale": calib.depth_scale,
        "depth_shift": calib.depth_shift,
        "anchor_mode": calib.anchor_mode,
        "optim_mode": calib.optim_mode,
        "num_robot_anchors": calib.num_robot_anchors,
        "num_table_anchors": calib.num_table_anchors,
        "jacobian_rank": calib.jacobian_rank,
        "jacobian_cond": calib.jacobian_cond,
        "param_std": calib.param_std,
        "grasp_pos_base": p_grasp.tolist(),
        "grasp_yaw_deg": float(np.degrees(obj_est.grasp_yaw_rad)),
        "use_yaw_alignment": bool(tool_x_des is not None),
        "obj_dims_cm": [round(v * 100.0, 2) for v in obj_est.obj_dims_m],
        "fusion_weight_depth": round(obj_est.fusion_weight_depth, 3),
        "sigma_depth_xy_cm": round(obj_est.sigma_depth_xy_m * 100.0, 2),
        "sigma_contact_xy_cm": round(obj_est.sigma_contact_xy_m * 100.0, 2) if np.isfinite(obj_est.sigma_contact_xy_m) else None,
        "adaptive_back_offset_cm": round(obj_est.adaptive_back_offset_m * 100.0, 2),
        "q_pregrasp": q_pre,
        "q_grasp": q_grp,
        "q_lift": q_lft,
        "ik_err_mm": float(err_grp * 1000.0),
        "kp_infer_ms": kp_ms,
        "depth_infer_ms": depth_ms,
        "vis_path": str(vis_path),
    }
    if "gt_R_cam_base" in meta and "gt_t_cam_base" in meta:
        R_gt = np.array(meta["gt_R_cam_base"], dtype=np.float64)
        t_gt = np.array(meta["gt_t_cam_base"], dtype=np.float64)
        cam_pos_est = -calib.R_cam_base.T @ calib.t_cam_base
        cam_pos_gt = -R_gt.T @ t_gt
        resp["cam_pos_err_cm"] = float(np.linalg.norm(cam_pos_est - cam_pos_gt) * 100.0)
        resp["cam_rot_err_deg"] = _rotation_error_deg(calib.R_cam_base, R_gt)
    if "gt_target_pos_base" in meta:
        gt_p = np.array(meta["gt_target_pos_base"], dtype=np.float64)
        resp["grasp_pos_err_cm"] = float(np.linalg.norm(p_grasp - gt_p) * 100.0)
        resp["grasp_xy_err_cm"] = float(np.linalg.norm(p_grasp[:2] - gt_p[:2]) * 100.0)
        if p_raw_baseline is not None:
            resp["raw_baseline_err_cm"] = float(np.linalg.norm(p_raw_baseline - gt_p) * 100.0)
        if p_robot_only is not None:
            resp["global_aligned_err_cm"] = float(np.linalg.norm(p_robot_only - gt_p) * 100.0)
    return resp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DepthPro2 + Robot-Anchored HTTP server in WSL2.")
    parser.add_argument(
        "--model",
        type=str,
        default="apple/DepthPro2-S",
        choices=[
            "apple/DepthPro2-S",
            "apple/DepthPro2-B",
            "apple/DepthPro2-L",
            "apple/DepthPro2-H",
        ],
    )
    parser.add_argument("--kp-ckpt", type=str, default=None, help="Optional RobotKeypointNet checkpoint for 100% RGB-only mode.")
    parser.add_argument("--no-open-vocab", action="store_true", help="Disable GroundingDINO + SAM open-vocab detector.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_depthpro2(args.model, kp_ckpt=args.kp_ckpt, use_open_vocab=(not args.no_open_vocab))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
