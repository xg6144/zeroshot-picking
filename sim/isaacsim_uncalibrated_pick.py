r"""Multi-Angle End-to-End Uncalibrated Single-RGB Zero-Shot Picking + GIF Recorder (Isaac Sim 5.1).

Evaluates 100% pure-RGB calibration-free picking across diverse arbitrary camera angles
(varying azimuth, elevation, distance, and unknown focal length) and automatically saves:
  - Per-angle GIFs: outputs/gifs/pick_angle_01.gif ...
  - Combined showcase GIF: outputs/gifs/uncalibrated_multi_angle_picking.gif
  - Quantitative JSON report: outputs/server/pick_summary.json

Run on Windows (inside your `isaacsim` conda env):
  python sim/isaacsim_uncalibrated_pick.py --multi-angle --save-gif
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


# Diverse camera viewpoints spanning wide azimuth (-75°..+75°), elevation (22°..54°), distance, and focal length
MULTI_ANGLE_PRESETS = [
    {"label": "Front-Left Wide",     "azim_deg": -55.0, "elev_deg": 32.0, "dist": 1.18, "focal_mm": 18.0, "target": "red_cube"},
    {"label": "Front-Center Std",    "azim_deg":   0.0, "elev_deg": 38.0, "dist": 1.25, "focal_mm": 21.0, "target": "green_box"},
    {"label": "Front-Right Narrow",  "azim_deg":  55.0, "elev_deg": 30.0, "dist": 1.32, "focal_mm": 25.0, "target": "red_cube"},
    {"label": "High Oblique Left",   "azim_deg": -30.0, "elev_deg": 54.0, "dist": 1.22, "focal_mm": 20.0, "target": "green_box"},
    {"label": "Low Side-Right",      "azim_deg":  75.0, "elev_deg": 23.0, "dist": 1.15, "focal_mm": 19.0, "target": "red_cube"},
    {"label": "Side-Left Medium",    "azim_deg": -72.0, "elev_deg": 36.0, "dist": 1.28, "focal_mm": 22.0, "target": "blue_can"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Angle Uncalibrated Single-RGB Picking + GIF Recorder.")
    parser.add_argument("--multi-angle", action="store_true", help="Run the 6 diverse preset camera angles.")
    parser.add_argument("--trials", type=int, default=6, help="Number of trials (used if not --multi-angle, or caps presets).")
    parser.add_argument("--target", type=str, default="red_cube", choices=["red_cube", "green_box", "blue_can"])
    parser.add_argument("--save-gif", action="store_true", help="Record per-angle and combined GIFs to outputs/gifs/.")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8000/plan_pick")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    return parser.parse_args()


def look_at_quaternion_wxyz(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    R = np.column_stack([right, up, -forward])
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w, x, y, z = 0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return np.array([w, x, y, z], dtype=np.float64)


def post_rgb_to_server(server_url: str, png_bytes: bytes, metadata: dict) -> dict:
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


def annotate_frame(Image, ImageDraw, rgb: np.ndarray, line1: str, line2: str, badge_color=(30, 150, 70), target_uv=None):
    """Draw a clean HUD banner on top of a camera frame for GIF recording."""
    img = Image.fromarray(rgb).resize((480, 360), Image.BILINEAR)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([(0, 0), (480, 46)], fill=(15, 18, 24, 210))
    draw.rectangle([(0, 0), (6, 46)], fill=(*badge_color, 255))
    draw.text((14, 6), line1, fill=(255, 255, 255, 255))
    draw.text((14, 25), line2, fill=(195, 235, 255, 255))
    if target_uv is not None:
        sx, sy = 480.0 / rgb.shape[1], 360.0 / rgb.shape[0]
        u, v = target_uv[0] * sx, target_uv[1] * sy
        r = 7
        draw.ellipse([(u - r, v - r), (u + r, v + r)], outline=(255, 230, 0, 255), width=2)
    return img.convert("P", palette=Image.ADAPTIVE, colors=192)


def apply_parallel_ag145_action(robot, ArticulationAction, q_cmd: np.ndarray, ag_idx: dict) -> None:
    """Apply joint target while enforcing real DH AG-145 4-bar parallelogram pad alignment.

    In the physical 4-bar linkage, q_tip == q_inner_knuckle keeps both distal pads strictly
    vertical (parallel | |) at every opening width. Tracking measured q_inner_knuckle (plus a
    small +0.035 rad toe-in bias under closing load) prevents the distal pads from splaying
    outward (/ \\) when contacting an object, and keeps the outer crank/rod visually synced.
    """
    q_eff = q_cmd.copy()
    if ag_idx:
        q_meas = robot.get_joint_positions()
        for prefix in ("1", "2"):
            k_i = ag_idx[f"k{prefix}"]
            t_i = ag_idx[f"t{prefix}"]
            q_k = float(q_meas[k_i])
            closing = float(q_cmd[k_i]) < q_k - 0.02
            closing_bias = 0.035 if closing else 0.0
            q_eff[t_i] = float(np.clip(q_k + closing_bias, -0.04, 1.04))
            if closing:
                fq_eff = float(np.clip(q_k / 1.49, 0.0, 0.6))
                q_eff[ag_idx[f"j{prefix}"]] = fq_eff
                q_eff[ag_idx[f"f{prefix}"]] = 0.5 * fq_eff
    robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_eff))


def move_smooth(
    world,
    robot,
    ArticulationAction,
    q_start: np.ndarray,
    q_end: np.ndarray,
    steps: int = 50,
    camera=None,
    gif_frames: list | None = None,
    frame_stride: int = 5,
    hud_fn=None,
    ag_idx: dict | None = None,
):
    for i in range(1, steps + 1):
        alpha = i / float(steps)
        t = 0.5 * (1.0 - math.cos(math.pi * alpha))
        q_cmd = (1.0 - t) * q_start + t * q_end
        apply_parallel_ag145_action(robot, ArticulationAction, q_cmd, ag_idx or {})
        world.step(render=True)
        if gif_frames is not None and camera is not None and (i % frame_stride == 0 or i == steps):
            rgba = camera.get_rgba()
            if rgba is not None and rgba.size > 0:
                gif_frames.append(hud_fn(rgba[:, :, :3].astype(np.uint8)))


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
    from PIL import Image, ImageDraw
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics, UsdShade
    from isaacsim.asset.importer.urdf import _urdf
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder, FixedCuboid
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from perception.fr3_kinematics import dh_ag145_mimic_joint_map

    urdf_dir = REPO_ROOT / "assets" / "fr3_dh145"
    urdf_path = urdf_dir / "fr3_dh145.urdf"
    if str(urdf_path).startswith("\\\\"):
        local_dir = Path(tempfile.gettempdir()) / "zeroshot_picking_assets" / "fr3_dh145"
        if local_dir.exists():
            shutil.rmtree(local_dir)
        shutil.copytree(urdf_dir, local_dir)
        urdf_path = local_dir / "fr3_dh145.urdf"

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane(z_position=-0.75)

    stage = world.stage
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(900.0)

    # Tabletop at z = 0.0
    world.scene.add(
        FixedCuboid(
            prim_path="/World/TableTop",
            name="table_top",
            position=np.array([0.28, 0.0, -0.02]),
            scale=np.array([1.05, 0.90, 0.04]),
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

    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    import_config.merge_fixed_joints = False
    import_config.fix_base = True
    import_config.import_inertia_tensor = True
    import_config.self_collision = False
    import_config.make_default_prim = False
    import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
    import_config.default_drive_strength = 2000.0
    import_config.default_position_drive_damping = 200.0

    status, robot_prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(urdf_path),
        import_config=import_config,
    )
    # Force all joint drives to 'force' mode (NOT 'acceleration', which scales torque by tiny link inertia!)
    # and raise PhysX articulation solver iterations for stiff, slip-free revolute finger contacts.
    for prim in stage.Traverse():
        p_str = str(prim.GetPath())
        if not p_str.startswith(robot_prim_path):
            continue
        for dtype in ("angular", "linear"):
            if prim.HasAPI(UsdPhysics.DriveAPI, dtype):
                UsdPhysics.DriveAPI(prim, dtype).GetTypeAttr().Set("force")
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            art_api = PhysxSchema.PhysxArticulationAPI(prim)
            art_api.CreateSolverPositionIterationCountAttr().Set(32)
            art_api.CreateSolverVelocityIterationCountAttr().Set(4)

    robot = world.scene.add(Robot(prim_path=robot_prim_path, name="fr3_dh145"))

    grip_material = PhysicsMaterial(
        prim_path="/World/PhysicsMaterials/HighFriction",
        static_friction=2.5,
        dynamic_friction=2.2,
        restitution=0.0,
    )
    try:
        PhysxSchema.PhysxMaterialAPI.Apply(grip_material.prim).CreateFrictionCombineModeAttr("max")
    except Exception:
        pass

    obj_init_poses = {
        "red_cube": np.array([0.40, -0.10, 0.03]),
        "blue_can": np.array([0.36, 0.12, 0.05]),
        "green_box": np.array([0.48, 0.02, 0.025]),
    }
    objects = {
        "red_cube": world.scene.add(
            DynamicCuboid(
                prim_path="/World/RedCube",
                name="red_cube",
                position=obj_init_poses["red_cube"],
                scale=np.array([0.06, 0.06, 0.06]),
                color=np.array([0.85, 0.15, 0.15]),
                mass=0.12,
                physics_material=grip_material,
            )
        ),
        "blue_can": world.scene.add(
            DynamicCylinder(
                prim_path="/World/BlueCan",
                name="blue_can",
                position=obj_init_poses["blue_can"],
                radius=0.032,
                height=0.10,
                color=np.array([0.15, 0.35, 0.85]),
                mass=0.12,
                physics_material=grip_material,
            )
        ),
        "green_box": world.scene.add(
            DynamicCuboid(
                prim_path="/World/GreenBox",
                name="green_box",
                position=obj_init_poses["green_box"],
                scale=np.array([0.08, 0.05, 0.05]),
                color=np.array([0.18, 0.72, 0.25]),
                mass=0.12,
                physics_material=grip_material,
            )
        ),
    }

    camera = Camera(prim_path="/World/PickCamera", resolution=(args.width, args.height))
    world.reset()
    camera.initialize()

    dof_names = list(robot.dof_names)
    kps = np.array(
        [
            400.0 if "tip_joint" in n else (200.0 if "inner_knuckle" in n else (100.0 if "finger" in n else 4000.0))
            for n in dof_names
        ],
        dtype=np.float32,
    )
    kds = np.array(
        [
            20.0 if "tip_joint" in n else (15.0 if "inner_knuckle" in n else (8.0 if "finger" in n else 400.0))
            for n in dof_names
        ],
        dtype=np.float32,
    )
    max_efforts = np.array(
        [
            15.0 if "tip_joint" in n else (5.0 if "inner_knuckle" in n else (10.0 if "finger" in n else 150.0))
            for n in dof_names
        ],
        dtype=np.float32,
    )
    ctrl = robot.get_articulation_controller()
    ctrl.set_gains(kps=kps, kds=kds)
    ctrl.set_max_efforts(max_efforts)
    try:
        robot.set_solver_position_iteration_count(32)
        robot.set_solver_velocity_iteration_count(4)
    except Exception:
        pass
    print(
        f"[AG-145 Init] effort_modes={set(ctrl.get_effort_modes())} | "
        f"knuckle kp/maxF=200/5.0Nm (~52N/pad) | tip kp/maxF=400/15.0Nm | solver_iters=32/4",
        flush=True,
    )

    ag_idx = {}
    req_ag = (
        "finger1_joint",
        "finger1_finger_joint",
        "finger1_inner_knuckle_joint",
        "finger1_finger_tip_joint",
        "finger2_joint",
        "finger2_finger_joint",
        "finger2_inner_knuckle_joint",
        "finger2_finger_tip_joint",
    )
    if all(n in dof_names for n in req_ag):
        ag_idx = {
            "j1": dof_names.index("finger1_joint"),
            "f1": dof_names.index("finger1_finger_joint"),
            "k1": dof_names.index("finger1_inner_knuckle_joint"),
            "t1": dof_names.index("finger1_finger_tip_joint"),
            "j2": dof_names.index("finger2_joint"),
            "f2": dof_names.index("finger2_finger_joint"),
            "k2": dof_names.index("finger2_inner_knuckle_joint"),
            "t2": dof_names.index("finger2_finger_tip_joint"),
        }

    # Bind high-friction rubber pad material to DH AG-145 distal tip colliders (strongerThanDescendants)
    try:
        mat_usd = UsdShade.Material(grip_material.prim)
        for prim in stage.Traverse():
            p_str = str(prim.GetPath())
            if p_str.startswith(robot_prim_path) and (
                "finger1_finger_tip_link" in p_str or "finger2_finger_tip_link" in p_str
            ):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    mat_usd, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
    except Exception:
        pass

    cam_prim = stage.GetPrimAtPath("/World/PickCamera")
    usd_cam = UsdGeom.Camera(cam_prim)
    horiz_aperture_mm = 20.955
    usd_cam.GetHorizontalApertureAttr().Set(horiz_aperture_mm)
    usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    # Balanced observation pose (TCP at z=0.23m: clears all objects AND stays well inside all 6 camera frames)
    obs_map = {
        "j1": 2.95,
        "j2": -1.38,
        "j3": 1.25,
        "j4": -1.44,
        "j5": -1.55,
        "j6": 0.20,
    } | dh_ag145_mimic_joint_map(0.55)
    q_obs = np.array([obs_map.get(n, 0.0) for n in dof_names], dtype=np.float32)

    def dict_to_q(q_dict: dict, grip_open_rad: float) -> np.ndarray:
        grip_map = dh_ag145_mimic_joint_map(grip_open_rad)
        out = np.zeros(len(dof_names), dtype=np.float32)
        for i, n in enumerate(dof_names):
            if n in q_dict:
                out[i] = float(q_dict[n])
            elif n in grip_map:
                out[i] = float(grip_map[n])
        return out

    # Build trial schedule
    if args.multi_angle:
        schedule = MULTI_ANGLE_PRESETS[: max(1, min(args.trials, len(MULTI_ANGLE_PRESETS)))]
    else:
        schedule = []
        for idx in range(args.trials):
            schedule.append(
                {
                    "label": f"Random View #{idx + 1}",
                    "azim_deg": float(rng.uniform(-75.0, 75.0)),
                    "elev_deg": float(rng.uniform(22.0, 52.0)),
                    "dist": float(rng.uniform(1.08, 1.38)),
                    "focal_mm": float(rng.uniform(17.0, 25.0)),
                    "target": args.target,
                }
            )

    gif_dir = REPO_ROOT / "outputs" / "gifs"
    if args.save_gif:
        gif_dir.mkdir(parents=True, exist_ok=True)

    look_target = np.array([0.25, 0.0, 0.16], dtype=np.float64)
    successes = 0
    results = []
    combined_gif_frames = []

    print(f"\n========== Multi-Angle 100% Pure-RGB Uncalibrated Picking ({len(schedule)} angles) ==========", flush=True)
    for trial_idx, cfg in enumerate(schedule):
        target_name = cfg["target"]
        label = cfg["label"]
        azim = math.radians(cfg["azim_deg"])
        elev = math.radians(cfg["elev_deg"])
        dist = cfg["dist"]
        focal_mm = cfg["focal_mm"]
        gt_focal_px = focal_mm / horiz_aperture_mm * args.width

        # Reset objects & robot
        for name, obj in objects.items():
            pos = obj_init_poses[name].copy()
            obj.set_world_pose(position=pos, orientation=np.array([1.0, 0.0, 0.0, 0.0]))
            obj.set_linear_velocity(np.zeros(3))
            obj.set_angular_velocity(np.zeros(3))

        robot.set_joint_positions(q_obs)
        robot.set_joint_velocities(np.zeros(len(dof_names), dtype=np.float32))
        for _ in range(25):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_obs))
            world.step(render=True)

        cam_pos = look_target + np.array([
            dist * math.cos(elev) * math.cos(azim),
            dist * math.cos(elev) * math.sin(azim),
            dist * math.sin(elev),
        ])
        cam_quat = look_at_quaternion_wxyz(cam_pos, look_target)
        camera.set_world_pose(position=cam_pos, orientation=cam_quat, camera_axes="usd")
        usd_cam.GetFocalLengthAttr().Set(focal_mm)

        for _ in range(8):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_obs))
            world.step(render=True)

        rgba = camera.get_rgba()
        rgb0 = rgba[:, :, :3].astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb0).save(buf, format="PNG")

        q_curr = robot.get_joint_positions()
        joint_map = {n: float(q_curr[i]) for i, n in enumerate(dof_names)}
        gt_target_pos, _ = objects[target_name].get_world_pose()
        gt_target_pos = np.asarray(gt_target_pos, dtype=np.float64)
        init_z = float(gt_target_pos[2])

        # Ground-truth camera extrinsics (evaluation-only, NEVER used by the perception algorithm)
        fwd_gt = (look_target - cam_pos) / np.linalg.norm(look_target - cam_pos)
        right_gt = np.cross(fwd_gt, np.array([0.0, 0.0, 1.0]))
        right_gt = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(right_gt) < 1e-6 else right_gt / np.linalg.norm(right_gt)
        up_gt = np.cross(right_gt, fwd_gt)
        gt_R_cb = np.vstack([right_gt, -up_gt, fwd_gt])
        gt_t_cb = -gt_R_cb @ cam_pos

        meta = {
            "joint_map": joint_map,
            "target_object": target_name,
            "gt_target_pos_base": gt_target_pos.tolist(),
            "gt_R_cam_base": gt_R_cb.tolist(),
            "gt_t_cam_base": gt_t_cb.tolist(),
        }
        resp = post_rgb_to_server(args.server_url, buf.getvalue(), meta)
        if not resp.get("ok"):
            print(f"[Angle {trial_idx + 1}: {label}] Plan failed: {resp.get('error')}", flush=True)
            results.append({"trial": trial_idx + 1, "label": label, "target": target_name, "success": False, "error": resp.get("error")})
            continue

        trial_frames = [] if args.save_gif else None
        header1 = f"Angle {trial_idx + 1}/{len(schedule)}: {label} (Az {cfg['azim_deg']:+.0f}deg, El {cfg['elev_deg']:.0f}deg, f={focal_mm:.0f}mm)"
        target_uv = resp.get("target_pixel_uv")

        if trial_frames is not None:
            # Pause briefly on initial uncalibrated RGB frame with detected target marker
            init_hud = annotate_frame(
                Image, ImageDraw, rgb0, header1,
                f"1-Shot RGB Calib: Est f*={resp['est_focal_px']:.0f}px (GT {gt_focal_px:.0f}px) | Target: {target_name}",
                badge_color=(40, 120, 220), target_uv=target_uv,
            )
            for _ in range(10):
                trial_frames.append(init_hud)

        q_pre = dict_to_q(resp["q_pregrasp"], grip_open_rad=0.55)
        q_grp_open = dict_to_q(resp["q_grasp"], grip_open_rad=0.55)
        q_grp_closed = dict_to_q(resp["q_grasp"], grip_open_rad=0.0)
        q_lft_closed = dict_to_q(resp["q_lift"], grip_open_rad=0.0)

        # Safe high-transit waypoint if j1 must rotate strongly (prevents sweeping/knocking tall objects like blue_can)
        j1_idx = dof_names.index("j1") if "j1" in dof_names else 0
        j2_idx = dof_names.index("j2") if "j2" in dof_names else 1
        j3_idx = dof_names.index("j3") if "j3" in dof_names else 2
        if abs(float(q_pre[j1_idx] - q_curr[j1_idx])) > 0.9:
            q_up = q_curr.copy()
            q_up[j2_idx] = -1.65
            q_up[j3_idx] = 0.70
            q_rot = q_pre.copy()
            q_rot[j2_idx] = -1.65
            q_rot[j3_idx] = 0.70
            move_smooth(
                world, robot, ArticulationAction, q_curr, q_up, steps=35,
                camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
                hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: SAFE TRANSIT ({target_name})", badge_color=(220, 160, 30)),
            )
            move_smooth(
                world, robot, ArticulationAction, q_up, q_rot, steps=60,
                camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
                hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: SAFE TRANSIT ({target_name})", badge_color=(220, 160, 30)),
            )
            q_start_pre = q_rot
        else:
            q_start_pre = q_curr

        move_smooth(
            world, robot, ArticulationAction, q_start_pre, q_pre, steps=60,
            camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
            hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: PRE-GRASP ({target_name})", badge_color=(220, 160, 30)),
        )
        move_smooth(
            world, robot, ArticulationAction, q_pre, q_grp_open, steps=50,
            camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
            hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: DESCEND ({target_name})", badge_color=(220, 130, 30)),
        )
        for _ in range(12):
            apply_parallel_ag145_action(robot, ArticulationAction, q_grp_open, ag_idx)
            world.step(render=True)
        move_smooth(
            world, robot, ArticulationAction, q_grp_open, q_grp_closed, steps=55,
            camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
            hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: GRASP (DH AG-145 closing)", badge_color=(180, 70, 210)),
        )
        for _ in range(25):
            apply_parallel_ag145_action(robot, ArticulationAction, q_grp_closed, ag_idx)
            world.step(render=True)
        if ag_idx:
            qm = robot.get_joint_positions()
            print(
                f"  [Gripper closed] q_k1={qm[ag_idx['k1']]:.2f} q_t1={qm[ag_idx['t1']]:.2f} | "
                f"q_k2={qm[ag_idx['k2']]:.2f} q_t2={qm[ag_idx['t2']]:.2f}",
                flush=True,
            )
        move_smooth(
            world, robot, ArticulationAction, q_grp_closed, q_lft_closed, steps=70,
            camera=camera, gif_frames=trial_frames, frame_stride=5, ag_idx=ag_idx,
            hud_fn=lambda im: annotate_frame(Image, ImageDraw, im, header1, f"Phase: LIFTING ({target_name})", badge_color=(40, 175, 90)),
        )
        for _ in range(15):
            apply_parallel_ag145_action(robot, ArticulationAction, q_lft_closed, ag_idx)
            world.step(render=True)

        final_pos, _ = objects[target_name].get_world_pose()
        lifted_cm = (float(final_pos[2]) - init_z) * 100.0
        xy_drift_cm = math.hypot(float(final_pos[0]) - float(gt_target_pos[0]), float(final_pos[1]) - float(gt_target_pos[1])) * 100.0
        ok = (8.0 <= lifted_cm <= 35.0) and (xy_drift_cm <= 25.0)
        if ok:
            successes += 1

        if trial_frames is not None:
            end_rgb = camera.get_rgba()[:, :, :3].astype(np.uint8)
            end_badge = (35, 185, 85) if ok else (215, 55, 55)
            end_txt = f"RESULT: {'SUCCESS' if ok else 'FAIL'} | Lifted +{lifted_cm:.1f}cm | 3D Err {resp.get('grasp_pos_err_cm', 0):.1f}cm"
            end_hud = annotate_frame(Image, ImageDraw, end_rgb, header1, end_txt, badge_color=end_badge)
            for _ in range(14):
                trial_frames.append(end_hud)

            trial_gif = gif_dir / f"pick_angle_{trial_idx + 1:02d}_{target_name}.gif"
            trial_frames[0].save(
                trial_gif,
                save_all=True,
                append_images=trial_frames[1:],
                duration=70,
                loop=0,
                optimize=True,
            )
            combined_gif_frames.extend(trial_frames)

        rec = {
            "trial": trial_idx + 1,
            "label": label,
            "target": target_name,
            "det_backend": resp.get("det_backend"),
            "det_score": round(resp.get("det_score", 0.0), 3),
            "azim_deg": cfg["azim_deg"],
            "elev_deg": cfg["elev_deg"],
            "focal_mm": focal_mm,
            "gt_focal_px": round(gt_focal_px, 1),
            "raw_focal_px": round(resp.get("raw_focal_px", 0.0), 1),
            "est_focal_px": round(resp["est_focal_px"], 1),
            "success": ok,
            "lifted_cm": round(lifted_cm, 2),
            "raw_baseline_err_cm": round(resp.get("raw_baseline_err_cm", float("nan")), 2),
            "global_aligned_err_cm": round(resp.get("global_aligned_err_cm", float("nan")), 2),
            "grasp_pos_err_cm": round(resp.get("grasp_pos_err_cm", float("nan")), 2),
            "grasp_xy_err_cm": round(resp.get("grasp_xy_err_cm", float("nan")), 2),
            "cam_rot_err_deg": round(resp.get("cam_rot_err_deg", float("nan")), 2),
            "cam_pos_err_cm": round(resp.get("cam_pos_err_cm", float("nan")), 2),
            "anchor_mode": resp.get("anchor_mode"),
            "num_robot_anchors": resp.get("num_robot_anchors"),
            "num_table_anchors": resp.get("num_table_anchors"),
            "jacobian_cond": round(resp.get("jacobian_cond", float("nan")), 1) if resp.get("jacobian_cond") is not None else None,
            "obj_dims_cm": resp.get("obj_dims_cm"),
            "use_yaw_alignment": resp.get("use_yaw_alignment"),
            "grasp_yaw_deg": round(resp.get("grasp_yaw_deg", 0.0), 1),
            "fusion_weight_depth": resp.get("fusion_weight_depth"),
            "adaptive_back_offset_cm": resp.get("adaptive_back_offset_cm"),
            "ik_err_mm": round(resp["ik_err_mm"], 2),
        }
        results.append(rec)
        print(
            f"[Angle {trial_idx + 1}/{len(schedule)} | {label:18s} | {target_name:9s}] "
            f"{'SUCCESS' if ok else 'FAIL   '} | lifted={lifted_cm:5.1f}cm | "
            f"3D={rec['grasp_pos_err_cm']:4.1f}cm (XY={rec['grasp_xy_err_cm']:4.1f}cm) | "
            f"R={rec['cam_rot_err_deg']:.2f}deg t={rec['cam_pos_err_cm']:.1f}cm | "
            f"yaw={'ON' if rec['use_yaw_alignment'] else 'off'} w_d={rec['fusion_weight_depth']}",
            flush=True,
        )

    if args.save_gif and combined_gif_frames:
        combined_path = gif_dir / "uncalibrated_multi_angle_picking.gif"
        combined_gif_frames[0].save(
            combined_path,
            save_all=True,
            append_images=combined_gif_frames[1:],
            duration=70,
            loop=0,
            optimize=True,
        )
        print(f"  Saved combined showcase GIF -> {combined_path}", flush=True)

    rate = 100.0 * successes / max(1, len(schedule))
    print("----------------------------------- PICK SUMMARY -----------------------------------", flush=True)
    print(f"  Multi-Angle Picking Success Rate: {successes}/{len(schedule)} ({rate:.1f}%)", flush=True)
    summary_path = REPO_ROOT / "outputs" / "server" / "pick_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"successes": successes, "trials": len(schedule), "success_rate_pct": rate, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"  Saved summary -> {summary_path}", flush=True)
    print("====================================================================================\n", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
