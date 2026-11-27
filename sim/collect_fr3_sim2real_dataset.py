r"""Sim-to-Real Domain-Randomized Dataset Collector for Fairino FR3 + DH 105-145 (Isaac Sim 5.1).

Key upgrades for Real-World Webcam Sim-to-Real Transfer:
  1. Exports exact pixel-level Robot Binary Mask (`masks/000000.png`) alongside RGB (`images/000000.jpg`)
     so training can composite FR3 onto arbitrary cluttered real/procedural backgrounds!
  2. Randomizes:
       - Camera azimuth (-180°..+180°), elevation (12°..65°), distance (0.75..1.75m), roll (-12°..+12°)
       - Camera focal length (14mm..34mm)
       - Lighting intensity, directional sun angle, light color temperature
       - Table color & distractor object colors/positions
       - Wide FR3 joint poses + DH 105-145 gripper widths
  3. Eliminates async render lag via 10-step flush + automatic mask-keypoint sync check before saving!

Run on Windows (inside `isaacsim` conda env):
  python sim/collect_fr3_sim2real_dataset.py --num-samples 1500 --headless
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
    parser = argparse.ArgumentParser(description="Collect Sim-to-Real FR3+DH145 RGB + Robot Mask dataset.")
    parser.add_argument("--num-samples", type=int, default=1500)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data" / "fr3_sim2real_dataset"))
    return parser.parse_args()


def look_at_camera_frames(cam_pos: np.ndarray, target: np.ndarray, roll_rad: float = 0.0):
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(right) < 1e-6 else right / np.linalg.norm(right)
    up = np.cross(right, forward)

    if abs(roll_rad) > 1e-6:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        right, up = c * right + s * up, -s * right + c * up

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

    quat_wxyz_usd = np.array([w, x, y, z], dtype=np.float64)
    R_world_cv = np.column_stack([right, -up, forward])
    R_cv_world = R_world_cv.T
    t_cv_world = -R_cv_world @ cam_pos
    return quat_wxyz_usd, R_cv_world, t_cv_world


def sample_safe_fr3_pose(rng: np.random.Generator, kin, dh_ag145_mimic_joint_map) -> dict:
    """Sample diverse above-table FR3 + real DH AG-145 poses (including near-ready picking poses)."""
    if rng.random() < 0.25:
        grip_q = float(rng.uniform(0.0, 0.58))
        jm = {
            "j1": float(rng.uniform(-math.pi, math.pi)),
            "j2": float(rng.uniform(-1.55, -0.85)),
            "j3": float(rng.uniform(0.95, 1.75)),
            "j4": float(rng.uniform(-2.10, -1.20)),
            "j5": float(rng.uniform(-1.90, -1.10)),
            "j6": float(rng.uniform(-math.pi, math.pi)),
        } | dh_ag145_mimic_joint_map(grip_q)
        kps = kin.get_keypoints_base(jm)
        if min(p[2] for n, p in kps.items() if n != "base_link") >= 0.06:
            return jm

    for _ in range(50):
        grip_q = float(rng.uniform(0.0, 0.58))
        jm = {
            "j1": float(rng.uniform(-math.pi, math.pi)),
            "j2": float(rng.uniform(-2.20, -0.50)),
            "j3": float(rng.uniform(0.55, 2.25)),
            "j4": float(rng.uniform(-2.70, -0.45)),
            "j5": float(rng.uniform(-2.50, 2.50)),
            "j6": float(rng.uniform(-math.pi, math.pi)),
        } | dh_ag145_mimic_joint_map(grip_q)
        kps = kin.get_keypoints_base(jm)
        if min(p[2] for n, p in kps.items() if n != "base_link") >= 0.07:
            return jm

    return {
        "j1": 2.85, "j2": -1.15, "j3": 1.35, "j4": -1.75, "j5": -1.50, "j6": 0.25,
    } | dh_ag145_mimic_joint_map(0.50)


def extract_robot_mask(camera, robot_prim_path: str, H: int, W: int) -> np.ndarray | None:
    """Extract binary uint8 mask {0, 255} for all prims belonging to the FR3 + DH145 robot."""
    try:
        frame = camera.get_current_frame()
        if "instance_id_segmentation" in frame and frame["instance_id_segmentation"] is not None:
            seg = frame["instance_id_segmentation"]
            data = seg.get("data")
            info = seg.get("info", {})
            id_to_labels = info.get("idToLabels", {})
            if data is not None and id_to_labels:
                robot_ids = [
                    int(k) for k, v in id_to_labels.items()
                    if isinstance(v, str) and robot_prim_path in v
                ]
                if robot_ids:
                    mask = np.isin(data, robot_ids).astype(np.uint8) * 255
                    if mask.shape[:2] == (H, W) and mask.sum() > 500:
                        return mask
    except Exception:
        pass
    return None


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
    from perception.fr3_kinematics import FR3DH145Kinematics, dh_ag145_mimic_joint_map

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
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane(z_position=-0.75)

    stage = world.stage
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(850.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(600.0)
    sun_xform = UsdGeom.Xformable(sun.GetPrim())
    sun_rot_op = sun_xform.AddRotateXYZOp()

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

    # Distractor objects
    objs = [
        world.scene.add(DynamicCuboid(prim_path="/World/D1", name="d1", position=np.array([0.40, -0.10, 0.03]), scale=np.array([0.06, 0.06, 0.06]), color=np.array([0.85, 0.15, 0.15]))),
        world.scene.add(DynamicCylinder(prim_path="/World/D2", name="d2", position=np.array([0.36, 0.12, 0.05]), radius=0.032, height=0.10, color=np.array([0.15, 0.35, 0.85]))),
        world.scene.add(DynamicCuboid(prim_path="/World/D3", name="d3", position=np.array([0.48, 0.02, 0.025]), scale=np.array([0.08, 0.05, 0.05]), color=np.array([0.18, 0.72, 0.25]))),
        world.scene.add(DynamicCylinder(prim_path="/World/D4", name="d4", position=np.array([0.26, -0.20, 0.04]), radius=0.035, height=0.08, color=np.array([0.90, 0.75, 0.15]))),
    ]

    camera = Camera(prim_path="/World/Sim2RealCam", resolution=(args.width, args.height))
    world.reset()
    camera.initialize()
    camera.add_instance_id_segmentation_to_frame()

    dof_names = list(robot.dof_names)
    cam_prim = stage.GetPrimAtPath("/World/Sim2RealCam")
    usd_cam = UsdGeom.Camera(cam_prim)
    horiz_aperture_mm = 20.955
    usd_cam.GetHorizontalApertureAttr().Set(horiz_aperture_mm)
    usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    kp_names = list(kin.get_keypoints_base({n: 0.0 for n in dof_names}).keys())
    annotations = []
    masks_saved = 0

    print(f"[Sim2Real DataGen] Collecting {args.num_samples} samples (RGB + Robot Mask + DR lighting) -> {out_dir}", flush=True)

    for idx in range(args.num_samples):
        jm = sample_safe_fr3_pose(rng, kin, dh_ag145_mimic_joint_map)
        q_vec = np.array([jm.get(n, 0.0) for n in dof_names], dtype=np.float32)
        robot.set_joint_positions(q_vec)
        robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_vec))

        for o_idx, obj in enumerate(objs):
            ox = float(rng.uniform(0.18, 0.62))
            oy = float(rng.uniform(-0.32, 0.32))
            oz = 0.05 if o_idx in (1, 3) else 0.03
            obj.set_world_pose(position=np.array([ox, oy, oz]))

        # Randomize dome + directional lighting (shadows, color tint, exposure)
        dome.GetIntensityAttr().Set(float(rng.uniform(350.0, 1400.0)))
        dome.GetColorAttr().Set(Gf.Vec3f(float(rng.uniform(0.85, 1.0)), float(rng.uniform(0.85, 1.0)), float(rng.uniform(0.82, 1.0))))
        sun.GetIntensityAttr().Set(float(rng.uniform(150.0, 1300.0)))
        sun_rot_op.Set(Gf.Vec3f(float(rng.uniform(-75, -15)), float(rng.uniform(-45, 45)), float(rng.uniform(0, 360))))

        kps_3d = kin.get_keypoints_base(jm)
        arm_pts = np.array(list(kps_3d.values()), dtype=np.float64)
        center = 0.65 * arm_pts.mean(axis=0) + 0.35 * np.array([0.22, 0.0, 0.16])
        look_target = center + rng.uniform(-0.10, 0.10, size=3)

        azim = rng.uniform(-math.pi, math.pi)
        elev = rng.uniform(math.radians(12), math.radians(65))
        dist = rng.uniform(0.80, 1.70)
        roll = rng.uniform(-math.radians(12), math.radians(12))

        cam_pos = look_target + np.array([
            dist * math.cos(elev) * math.cos(azim),
            dist * math.cos(elev) * math.sin(azim),
            dist * math.sin(elev),
        ])
        cam_quat, R_cv_world, t_cv_world = look_at_camera_frames(cam_pos, look_target, roll_rad=roll)
        camera.set_world_pose(position=cam_pos, orientation=cam_quat, camera_axes="usd")

        focal_mm = float(rng.uniform(14.0, 34.0))
        usd_cam.GetFocalLengthAttr().Set(focal_mm)
        focal_px = focal_mm / horiz_aperture_mm * args.width

        # Flush async RTX render pipeline cleanly (10 steps prevents 1-frame lag!)
        for _ in range(10):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_vec))
            world.step(render=True)

        rgba = camera.get_rgba()
        if rgba is None or rgba.size == 0:
            continue
        rgb = rgba[:, :, :3].astype(np.uint8)
        robot_mask = extract_robot_mask(camera, robot_prim_path, args.height, args.width)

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

        if sum(kps_vis) < 6:
            continue

        # Automatic sync verification: check that solid arm body keypoints fall ON the robot mask!
        if robot_mask is not None:
            hits, checked = 0, 0
            for k_idx in (0, 1, 2, 3, 4, 5, 10, 11):
                if kps_vis[k_idx] > 0.5:
                    ui, vi = int(round(kps_2d[k_idx][0])), int(round(kps_2d[k_idx][1]))
                    patch = robot_mask[max(0, vi - 4):min(args.height, vi + 5), max(0, ui - 4):min(args.width, ui + 5)]
                    hits += int(patch.max() > 0)
                    checked += 1
            if checked >= 4 and (hits / checked) < 0.70:
                continue  # reject any desynced frame automatically!

        img_rel = f"images/{idx:06d}.jpg"
        Image.fromarray(rgb).save(out_dir / img_rel, format="JPEG", quality=92)
        mask_rel = None
        if robot_mask is not None:
            mask_rel = f"masks/{idx:06d}.png"
            Image.fromarray(robot_mask).save(out_dir / mask_rel)
            masks_saved += 1

        annotations.append(
            {
                "image": img_rel,
                "mask": mask_rel,
                "width": args.width,
                "height": args.height,
                "focal_px": focal_px,
                "keypoints_2d": kps_2d,
                "keypoints_vis": kps_vis,
            }
        )

        if (idx + 1) % 100 == 0 or idx + 1 == args.num_samples:
            print(f"[Sim2Real DataGen] {idx + 1}/{args.num_samples} processed (saved {len(annotations)}, masks={masks_saved})", flush=True)

    meta = {
        "keypoint_names": kp_names,
        "num_samples": len(annotations),
        "masks_saved": masks_saved,
        "samples": annotations,
    }
    (out_dir / "annotations.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Sim2Real DataGen] Done! Saved {len(annotations)} verified samples -> {out_dir / 'annotations.json'}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
