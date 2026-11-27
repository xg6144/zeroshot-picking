r"""Windows Isaac Sim 5.1 benchmark for uncalibrated single-RGB zero-shot picking.

Spawns:
  - Tabletop at z = 0.75 m (no Z-fighting with ground plane)
  - Fairino FR3 + DH 105-145 parallel gripper mounted on tabletop at (0, 0, 0.75)
  - 3 pickable target objects on the tabletop
  - External RGB camera at RANDOM position, orientation, and focal length (unknown to server)

Sends single RGB image + robot joint angles + (optionally noisy) 2D robot keypoints to
the WSL2 DepthPro2 + Robot-Anchored Calibration server and prints a quantitative comparison:
  Raw DepthPro2 vs. Robot-Anchored DepthPro2 (focal error, camera pose error, object 3D error).

Run on Windows (inside your `isaacsim` conda env):
  python sim/isaacsim_uncalibrated_bench.py
"""

import argparse
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Sim randomized-camera RGB benchmark.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without GUI.")
    parser.add_argument("--keep-open", action="store_true", help="Keep GUI window open after benchmark finishes.")
    parser.add_argument("--num-views", type=int, default=5, help="Number of random camera views to evaluate.")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8000/infer", help="WSL2 server URL.")
    parser.add_argument("--width", type=int, default=640, help="Camera width in pixels.")
    parser.add_argument("--height", type=int, default=480, help="Camera height in pixels.")
    parser.add_argument("--kp-noise", type=float, default=2.0, help="Gaussian 2D keypoint noise std (px) when not --rgb-only.")
    parser.add_argument("--rgb-only", action="store_true", help="Do NOT send 2D robot keypoints; server detects them from RGB.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--vulkan",
        action="store_true",
        help="Use Vulkan instead of D3D12 (D3D12 is default on Windows to avoid R610+ rtx.scenedb crash).",
    )
    return parser.parse_args()


def look_at_camera_frames(cam_pos: np.ndarray, target: np.ndarray):
    """Return (quat_wxyz_usd, R_cv_world, t_cv_world) for a camera looking at target.

    USD camera frame: +X right, +Y up, -Z forward.
    OpenCV camera frame: +X right, +Y down, +Z forward.
    """
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    # R_world_usd: columns are USD camera axes in world coordinates
    R = np.column_stack([right, up, -forward])
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    quat_wxyz_usd = np.array([w, x, y, z], dtype=np.float64)

    # OpenCV camera axes in world: +X=right, +Y=-up, +Z=forward
    R_world_cv = np.column_stack([right, -up, forward])
    R_cv_world = R_world_cv.T
    t_cv_world = -R_cv_world @ cam_pos
    return quat_wxyz_usd, R_cv_world, t_cv_world


def project_world_point(
    p_world: np.ndarray,
    R_cv_world: np.ndarray,
    t_cv_world: np.ndarray,
    focal_px: float,
    width: int,
    height: int,
):
    p_cam = R_cv_world @ p_world + t_cv_world
    if p_cam[2] <= 0.05:
        return None
    u = focal_px * (p_cam[0] / p_cam[2]) + 0.5 * width
    v = focal_px * (p_cam[1] / p_cam[2]) + 0.5 * height
    if 4.0 <= u < width - 4.0 and 4.0 <= v < height - 4.0:
        return np.array([u, v], dtype=np.float64)
    return None


def post_rgb_to_server(server_url: str, png_bytes: bytes, metadata: dict) -> dict:
    """Send multipart/form-data request using Python stdlib."""
    boundary = "----ZeroShotPickingBoundary7MA4YWxkTrZu0gW"
    meta_json = json.dumps(metadata).encode("utf-8")

    body = io.BytesIO()
    body.write(f"--{boundary}\r\n".encode("ascii"))
    body.write(b'Content-Disposition: form-data; name="metadata"\r\n\r\n')
    body.write(meta_json)
    body.write(b"\r\n")

    body.write(f"--{boundary}\r\n".encode("ascii"))
    body.write(b'Content-Disposition: form-data; name="image"; filename="frame.png"\r\n')
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(png_bytes)
    body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode("ascii"))

    req = urllib.request.Request(
        server_url,
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    from isaacsim import SimulationApp

    extra_args = [] if args.vulkan else ["--/app/vulkan=false"]
    simulation_app = SimulationApp(
        {
            "headless": args.headless,
            "width": 1280,
            "height": 720,
            "multi_gpu": False,
            "extra_args": extra_args,
        }
    )

    import omni.kit.commands
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder, FixedCuboid
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from perception.fr3_kinematics import FR3DH145Kinematics

    urdf_dir = REPO_ROOT / "assets" / "fr3_dh145"
    urdf_path = urdf_dir / "fr3_dh145.urdf"
    if not urdf_path.exists():
        raise FileNotFoundError(f"Combined URDF not found: {urdf_path}")

    # Stage locally on Windows to avoid USD crash on \\wsl.localhost UNC paths
    if str(urdf_path).startswith("\\\\"):
        local_dir = Path(tempfile.gettempdir()) / "zeroshot_picking_assets" / "fr3_dh145"
        if local_dir.exists():
            shutil.rmtree(local_dir)
        shutil.copytree(urdf_dir, local_dir)
        urdf_path = local_dir / "fr3_dh145.urdf"
        print(f"[Sim] Staged URDF locally: {urdf_path}")

    kin = FR3DH145Kinematics(urdf_path)

    world = World(stage_units_in_meters=1.0)
    # Place ground plane at z = -0.75 m so tabletop stays at z = 0.0 (no Z-fighting,
    # and fixed-base URDF root stays cleanly at world origin (0, 0, 0)).
    world.scene.add_default_ground_plane(z_position=-0.75)

    stage = world.stage
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(900.0)

    # Tabletop surface at z = 0.0 m (thickness 4 cm, pedestal down to z = -0.75 m)
    TABLE_Z = 0.0
    TABLE_THICK = 0.04
    world.scene.add(
        FixedCuboid(
            prim_path="/World/TableTop",
            name="table_top",
            position=np.array([0.28, 0.0, TABLE_Z - 0.5 * TABLE_THICK]),
            scale=np.array([1.05, 0.90, TABLE_THICK]),
            color=np.array([0.62, 0.52, 0.42]),
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/TablePedestal",
            name="table_pedestal",
            position=np.array([0.28, 0.0, -0.395]),
            scale=np.array([0.50, 0.50, 0.71]),
            color=np.array([0.28, 0.30, 0.34]),
        )
    )

    # Import FR3 + DH 105-145 at world origin (0, 0, 0) on top of the table
    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    import_config.merge_fixed_joints = False
    import_config.fix_base = True
    import_config.import_inertia_tensor = True
    import_config.self_collision = False
    import_config.make_default_prim = False

    status, robot_prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(urdf_path),
        import_config=import_config,
    )
    robot_base_world = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    robot = world.scene.add(
        Robot(
            prim_path=robot_prim_path,
            name="fr3_dh145",
        )
    )

    # Target pickable objects placed on top of the table
    objects = {
        "red_cube": world.scene.add(
            DynamicCuboid(
                prim_path="/World/RedCube",
                name="red_cube",
                position=np.array([0.40, -0.10, TABLE_Z + 0.03]),
                scale=np.array([0.06, 0.06, 0.06]),
                color=np.array([0.85, 0.15, 0.15]),
            )
        ),
        "blue_can": world.scene.add(
            DynamicCylinder(
                prim_path="/World/BlueCan",
                name="blue_can",
                position=np.array([0.36, 0.12, TABLE_Z + 0.05]),
                radius=0.032,
                height=0.10,
                color=np.array([0.15, 0.35, 0.85]),
            )
        ),
        "green_box": world.scene.add(
            DynamicCuboid(
                prim_path="/World/GreenBox",
                name="green_box",
                position=np.array([0.48, 0.02, TABLE_Z + 0.025]),
                scale=np.array([0.08, 0.05, 0.05]),
                color=np.array([0.18, 0.72, 0.25]),
            )
        ),
    }

    camera = Camera(
        prim_path="/World/RandomCamera",
        resolution=(args.width, args.height),
    )

    world.reset()
    camera.initialize()

    # Non-degenerate 3D ready pose for FR3 + open DH 105-145 gripper
    dof_names = list(robot.dof_names)
    ready_map = {
        "j1": 2.85,
        "j2": -1.05,
        "j3": 1.35,
        "j4": -1.85,
        "j5": -1.45,
        "j6": 0.30,
        "gripper_left_finger_joint": 0.055,
        "gripper_right_finger_joint": 0.055,
    }
    q_init = np.array([ready_map.get(n, 0.0) for n in dof_names], dtype=np.float32)
    robot.set_joint_positions(q_init)
    robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_init))

    for _ in range(25):
        robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_init))
        world.step(render=True)

    look_target = np.array([0.22, 0.0, TABLE_Z + 0.16], dtype=np.float64)
    cam_prim = stage.GetPrimAtPath("/World/RandomCamera")
    usd_cam = UsdGeom.Camera(cam_prim)
    horiz_aperture_mm = 20.955
    usd_cam.GetHorizontalApertureAttr().Set(horiz_aperture_mm)
    usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    raw_f_errs, ref_f_errs = [], []
    cam_pos_errs, cam_rot_errs = [], []
    raw_obj_errs, aligned_obj_errs = [], []

    print(f"\n========== Uncalibrated Single-RGB Benchmark ({args.num_views} random views, kp_noise={args.kp_noise}px) ==========")
    for view_idx in range(args.num_views):
        azim = rng.uniform(-math.radians(85), math.radians(85))
        elev = rng.uniform(math.radians(20), math.radians(52))
        dist = rng.uniform(1.05, 1.45)

        cam_pos = look_target + np.array([
            dist * math.cos(elev) * math.cos(azim),
            dist * math.cos(elev) * math.sin(azim),
            dist * math.sin(elev),
        ])
        cam_quat, R_cv_world, t_cv_world = look_at_camera_frames(cam_pos, look_target)
        camera.set_world_pose(position=cam_pos, orientation=cam_quat, camera_axes="usd")

        # Random unknown focal length (wider range so full FR3 + objects stay in view)
        focal_mm = float(rng.uniform(16.0, 26.0))
        usd_cam.GetFocalLengthAttr().Set(focal_mm)
        gt_focal_px = focal_mm / horiz_aperture_mm * args.width

        for _ in range(8):
            world.step(render=True)

        rgba = camera.get_rgba()
        if rgba is None or rgba.size == 0:
            print(f"[View {view_idx + 1}] Warning: empty camera frame.")
            continue
        rgb = rgba[:, :, :3].astype(np.uint8)

        # Current robot joint state
        q_curr = robot.get_joint_positions()
        joint_map = {n: float(q_curr[i]) for i, n in enumerate(dof_names)}

        # Compute camera extrinsics relative to robot base_link frame
        # p_world = p_base + robot_base_world  =>  p_cam = R_cv_world @ p_base + (R_cv_world @ robot_base_world + t_cv_world)
        R_cam_base_gt = R_cv_world
        t_cam_base_gt = R_cv_world @ robot_base_world + t_cv_world

        # Project robot keypoints to 2D (+ Gaussian noise to simulate 2D keypoint detector)
        kp_3d_base = kin.get_keypoints_base(joint_map)
        robot_kps_2d = {}
        for k_name, p_base in kp_3d_base.items():
            uv = project_world_point(p_base + robot_base_world, R_cv_world, t_cv_world, gt_focal_px, args.width, args.height)
            if uv is not None:
                noisy_uv = uv + rng.normal(0.0, args.kp_noise, size=2)
                noisy_uv[0] = float(np.clip(noisy_uv[0], 0.0, args.width - 1.0))
                noisy_uv[1] = float(np.clip(noisy_uv[1], 0.0, args.height - 1.0))
                robot_kps_2d[k_name] = noisy_uv.tolist()

        # Project target object centers to 2D & record GT 3D in base_link frame
        obj_pixels_2d = {}
        gt_objects_base = {}
        for obj_name, obj_prim in objects.items():
            pos_w, _ = obj_prim.get_world_pose()
            pos_w = np.asarray(pos_w, dtype=np.float64)
            gt_objects_base[obj_name] = (pos_w - robot_base_world).tolist()
            uv = project_world_point(pos_w, R_cv_world, t_cv_world, gt_focal_px, args.width, args.height)
            if uv is not None:
                obj_pixels_2d[obj_name] = uv.tolist()

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")

        meta = {
            "view_idx": view_idx,
            "gt_focal_px": gt_focal_px,
            "gt_R_cam_base": R_cam_base_gt.tolist(),
            "gt_t_cam_base": t_cam_base_gt.tolist(),
            "joint_map": joint_map,
            "object_pixels_2d": obj_pixels_2d,
            "gt_objects_base": gt_objects_base,
        }
        if not args.rgb_only:
            meta["robot_keypoints_2d"] = robot_kps_2d

        try:
            resp = post_rgb_to_server(args.server_url, buf.getvalue(), meta)
            raw_f = resp["raw_focal_err_pct"]
            ref_f = resp.get("refined_focal_err_pct", float("nan"))
            c_pos = resp.get("cam_pos_err_cm", float("nan"))
            c_rot = resp.get("cam_rot_err_deg", float("nan"))
            o_raw = resp.get("mean_obj_err_raw_cm", float("nan"))
            o_our = resp.get("mean_obj_err_aligned_cm", float("nan"))

            raw_f_errs.append(raw_f)
            if not math.isnan(ref_f):
                ref_f_errs.append(ref_f)
            if not math.isnan(c_pos):
                cam_pos_errs.append(c_pos)
                cam_rot_errs.append(c_rot)
            if not math.isnan(o_raw):
                raw_obj_errs.append(o_raw)
            if not math.isnan(o_our):
                aligned_obj_errs.append(o_our)

            print(
                f"[View {view_idx + 1}/{args.num_views}] kps={len(robot_kps_2d):2d} | "
                f"f_err: Raw {raw_f:5.1f}% -> Ours {ref_f:4.1f}% | "
                f"Cam: {c_pos:4.1f}cm, {c_rot:3.1f}deg | "
                f"Obj 3D err: Raw {o_raw:6.1f}cm -> Ours {o_our:4.1f}cm | "
                f"({resp['inference_ms']:.1f}ms)"
            )
        except Exception as exc:
            print(f"[View {view_idx + 1}] Server request failed: {exc}")

    print("----------------------------------- SUMMARY -----------------------------------", flush=True)
    summary = {
        "num_views": args.num_views,
        "kp_noise_px": args.kp_noise,
        "mean_raw_focal_err_pct": float(np.mean(raw_f_errs)) if raw_f_errs else None,
        "mean_refined_focal_err_pct": float(np.mean(ref_f_errs)) if ref_f_errs else None,
        "mean_cam_pos_err_cm": float(np.mean(cam_pos_errs)) if cam_pos_errs else None,
        "mean_cam_rot_err_deg": float(np.mean(cam_rot_errs)) if cam_rot_errs else None,
        "mean_raw_obj_err_cm": float(np.mean(raw_obj_errs)) if raw_obj_errs else None,
        "mean_aligned_obj_err_cm": float(np.mean(aligned_obj_errs)) if aligned_obj_errs else None,
    }
    if raw_f_errs:
        print(f"  Mean Focal Length Error : Raw DepthPro2 = {summary['mean_raw_focal_err_pct']:.2f}%  -->  Ours = {summary['mean_refined_focal_err_pct']:.2f}%", flush=True)
    if cam_pos_errs:
        print(f"  Mean Camera Pose Error  : {summary['mean_cam_pos_err_cm']:.2f} cm, {summary['mean_cam_rot_err_deg']:.2f} deg", flush=True)
    if raw_obj_errs and aligned_obj_errs:
        print(f"  Mean Object 3D Error    : Raw DepthPro2 = {summary['mean_raw_obj_err_cm']:.2f} cm  -->  Ours = {summary['mean_aligned_obj_err_cm']:.2f} cm", flush=True)
    summary_path = REPO_ROOT / "outputs" / "server" / "benchmark_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Saved summary to {summary_path}", flush=True)
    print("===============================================================================\n", flush=True)

    if not args.headless and args.keep_open:
        print("Keeping Isaac Sim open (--keep-open). Close the window to exit.")
        while simulation_app.is_running():
            world.step(render=True)

    simulation_app.close()


if __name__ == "__main__":
    main()
