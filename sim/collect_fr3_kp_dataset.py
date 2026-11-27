r"""Collect a domain-randomized single-RGB dataset of Fairino FR3 + DH 105-145 in Isaac Sim.

Randomizes:
  - Camera position (hemisphere around workspace) and orientation (look-at + jitter)
  - Camera focal length (15mm ~ 32mm)
  - FR3 joint angles (diverse collision-free above-table poses) + DH 105-145 gripper width
  - Dome lighting intensity & tabletop color + distractor object positions

Saves:
  data/fr3_kp_dataset/
    images/000000.jpg ...
    annotations.json

Run on Windows (inside `isaacsim` conda env):
  python sim/collect_fr3_kp_dataset.py --num-samples 600 --headless
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FR3+DH145 2D keypoint dataset in Isaac Sim.")
    parser.add_argument("--num-samples", type=int, default=600, help="Number of RGB frames to generate.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data" / "fr3_kp_dataset"))
    return parser.parse_args()


def look_at_camera_frames(cam_pos: np.ndarray, target: np.ndarray, roll_rad: float = 0.0):
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    # Apply camera roll around forward axis
    if abs(roll_rad) > 1e-6:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        right_r = c * right + s * up
        up_r = -s * right + c * up
        right, up = right_r, up_r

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
    R_world_cv = np.column_stack([right, -up, forward])
    R_cv_world = R_world_cv.T
    t_cv_world = -R_cv_world @ cam_pos
    return quat_wxyz_usd, R_cv_world, t_cv_world


def sample_safe_fr3_pose(rng: np.random.Generator, kin) -> dict:
    """Sample a collision-free FR3 + DH 105-145 pose above the tabletop (z >= 0.08m)."""
    for _ in range(50):
        j1 = float(rng.uniform(-math.pi, math.pi))
        j2 = float(rng.uniform(-2.15, -0.55))
        j3 = float(rng.uniform(0.65, 2.20))
        j4 = float(rng.uniform(-2.60, -0.60))
        j5 = float(rng.uniform(-2.40, 2.40))
        j6 = float(rng.uniform(-math.pi, math.pi))
        grip = float(rng.uniform(0.01, 0.07))
        jm = {
            "j1": j1,
            "j2": j2,
            "j3": j3,
            "j4": j4,
            "j5": j5,
            "j6": j6,
            "gripper_left_finger_joint": grip,
            "gripper_right_finger_joint": grip,
        }
        kps = kin.get_keypoints_base(jm)
        min_z = min(p[2] for name, p in kps.items() if name != "base_link")
        if min_z >= 0.08:
            return jm
    return {
        "j1": 2.85,
        "j2": -1.05,
        "j3": 1.35,
        "j4": -1.85,
        "j5": -1.45,
        "j6": 0.30,
        "gripper_left_finger_joint": 0.055,
        "gripper_right_finger_joint": 0.055,
    }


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
    if str(urdf_path).startswith("\\\\"):
        local_dir = Path(tempfile.gettempdir()) / "zeroshot_picking_assets" / "fr3_dh145"
        if local_dir.exists():
            shutil.rmtree(local_dir)
        shutil.copytree(urdf_dir, local_dir)
        urdf_path = local_dir / "fr3_dh145.urdf"

    kin = FR3DH145Kinematics(urdf_path)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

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

    status, robot_prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(urdf_path),
        import_config=import_config,
    )
    robot = world.scene.add(Robot(prim_path=robot_prim_path, name="fr3_dh145"))

    # Distractor objects on the table
    objs = [
        world.scene.add(
            DynamicCuboid(
                prim_path="/World/RedCube",
                name="red_cube",
                position=np.array([0.40, -0.10, 0.03]),
                scale=np.array([0.06, 0.06, 0.06]),
                color=np.array([0.85, 0.15, 0.15]),
            )
        ),
        world.scene.add(
            DynamicCylinder(
                prim_path="/World/BlueCan",
                name="blue_can",
                position=np.array([0.36, 0.12, 0.05]),
                radius=0.032,
                height=0.10,
                color=np.array([0.15, 0.35, 0.85]),
            )
        ),
        world.scene.add(
            DynamicCuboid(
                prim_path="/World/GreenBox",
                name="green_box",
                position=np.array([0.48, 0.02, 0.025]),
                scale=np.array([0.08, 0.05, 0.05]),
                color=np.array([0.18, 0.72, 0.25]),
            )
        ),
    ]

    camera = Camera(prim_path="/World/DataCamera", resolution=(args.width, args.height))
    world.reset()
    camera.initialize()

    dof_names = list(robot.dof_names)
    cam_prim = stage.GetPrimAtPath("/World/DataCamera")
    usd_cam = UsdGeom.Camera(cam_prim)
    horiz_aperture_mm = 20.955
    usd_cam.GetHorizontalApertureAttr().Set(horiz_aperture_mm)
    usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    # Canonical ordered keypoint list (12 keypoints)
    kp_names = list(kin.get_keypoints_base({n: 0.0 for n in dof_names}).keys())

    annotations = []
    print(f"[DataGen] Collecting {args.num_samples} domain-randomized RGB samples -> {out_dir}", flush=True)

    for idx in range(args.num_samples):
        # 1. Randomize FR3 + DH 105-145 joint pose
        jm = sample_safe_fr3_pose(rng, kin)
        q_vec = np.array([jm.get(n, 0.0) for n in dof_names], dtype=np.float32)
        robot.set_joint_positions(q_vec)
        robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_vec))

        # 2. Randomize distractor object positions on table
        for o_idx, obj in enumerate(objs):
            ox = float(rng.uniform(0.22, 0.60))
            oy = float(rng.uniform(-0.28, 0.28))
            oz = 0.05 if o_idx == 1 else 0.03
            obj.set_world_pose(position=np.array([ox, oy, oz]))

        # 3. Randomize dome light intensity
        dome.GetIntensityAttr().Set(float(rng.uniform(500.0, 1400.0)))

        # 4. Compute robot center to frame camera around robot + workspace
        kps_3d = kin.get_keypoints_base(jm)
        arm_pts = np.array(list(kps_3d.values()), dtype=np.float64)
        center = 0.65 * arm_pts.mean(axis=0) + 0.35 * np.array([0.22, 0.0, 0.16])
        look_target = center + rng.uniform(-0.08, 0.08, size=3)

        azim = rng.uniform(-math.pi, math.pi)
        elev = rng.uniform(math.radians(15), math.radians(60))
        dist = rng.uniform(0.90, 1.65)
        roll = rng.uniform(-math.radians(8), math.radians(8))

        cam_pos = look_target + np.array([
            dist * math.cos(elev) * math.cos(azim),
            dist * math.cos(elev) * math.sin(azim),
            dist * math.sin(elev),
        ])
        cam_quat, R_cv_world, t_cv_world = look_at_camera_frames(cam_pos, look_target, roll_rad=roll)
        camera.set_world_pose(position=cam_pos, orientation=cam_quat, camera_axes="usd")

        focal_mm = float(rng.uniform(15.0, 30.0))
        usd_cam.GetFocalLengthAttr().Set(focal_mm)
        focal_px = focal_mm / horiz_aperture_mm * args.width

        for _ in range(10):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_vec))
            world.step(render=True)

        rgba = camera.get_rgba()
        if rgba is None or rgba.size == 0:
            continue
        rgb = rgba[:, :, :3].astype(np.uint8)

        # Project actual post-step robot keypoints to 2D
        q_actual = robot.get_joint_positions()
        jm_actual = {n: float(q_actual[i]) for i, n in enumerate(dof_names)}
        kps_3d_actual = kin.get_keypoints_base(jm_actual)

        kps_2d = []
        kps_vis = []
        for k_name in kp_names:
            p_cam = R_cv_world @ kps_3d_actual[k_name] + t_cv_world
            if p_cam[2] <= 0.05:
                kps_2d.append([0.0, 0.0])
                kps_vis.append(0.0)
            else:
                u = float(focal_px * (p_cam[0] / p_cam[2]) + 0.5 * args.width)
                v = float(focal_px * (p_cam[1] / p_cam[2]) + 0.5 * args.height)
                in_bounds = 2.0 <= u < args.width - 2.0 and 2.0 <= v < args.height - 2.0
                kps_2d.append([u, v])
                kps_vis.append(1.0 if in_bounds else 0.0)

        # Require at least 6 visible keypoints in frame
        if sum(kps_vis) < 6:
            continue

        img_rel = f"images/{idx:06d}.jpg"
        Image.fromarray(rgb).save(out_dir / img_rel, format="JPEG", quality=92)
        annotations.append(
            {
                "image": img_rel,
                "width": args.width,
                "height": args.height,
                "focal_px": focal_px,
                "keypoints_2d": kps_2d,
                "keypoints_vis": kps_vis,
            }
        )

        if (idx + 1) % 50 == 0 or idx + 1 == args.num_samples:
            print(f"[DataGen] {idx + 1}/{args.num_samples} processed (saved {len(annotations)})", flush=True)

    meta = {
        "keypoint_names": kp_names,
        "num_samples": len(annotations),
        "samples": annotations,
    }
    (out_dir / "annotations.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DataGen] Done! Saved {len(annotations)} samples to {out_dir / 'annotations.json'}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
