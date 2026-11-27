r"""Publication-Grade Automated Open-Vocabulary Ablation Benchmark (Isaac Sim 5.1).

Evaluates 100% pure-RGB uncalibrated single-shot zero-shot picking across:
  - N randomized camera viewpoints (azimuth, elevation, distance) & unknown focal lengths
  - 6 diverse tabletop objects queried strictly by natural language prompts via GroundingDINO + SAM
  - Side-by-side ablation on every trial:
      1. Raw DepthPro2-L (no robot/table alignment)
      2. Global Robot-Anchored DepthPro2-L (no local table-relative/contact fusion)
      3. Ours Full (Coupled 2D+3D BA + Local Table-Relative & Bottom-Contact Fusion + Open-Vocab)

Outputs:
  - outputs/paper/ablation_results.json
  - outputs/paper/ablation_table.md

Run on Windows (inside your `isaacsim` conda env):
  python sim/isaacsim_paper_benchmark.py --trials 30 --headless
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


# 6 diverse objects queried by natural language text prompts (Open-Vocabulary!)
OBJECT_CATALOG = [
    {"name": "red_cube",     "prompt": "red cube",      "kind": "box",      "scale": [0.06, 0.06, 0.06], "color": [0.85, 0.15, 0.15], "z0": 0.030},
    {"name": "green_box",    "prompt": "green box",     "kind": "box",      "scale": [0.08, 0.05, 0.05], "color": [0.18, 0.72, 0.25], "z0": 0.025},
    {"name": "blue_can",     "prompt": "blue cylinder", "kind": "cylinder", "radius": 0.032, "height": 0.095, "color": [0.15, 0.35, 0.85], "z0": 0.048},
    {"name": "yellow_cup",   "prompt": "yellow cup",    "kind": "cylinder", "radius": 0.034, "height": 0.085, "color": [0.92, 0.78, 0.12], "z0": 0.043},
    {"name": "orange_brick", "prompt": "orange box",    "kind": "box",      "scale": [0.075, 0.048, 0.055], "color": [0.95, 0.45, 0.10], "z0": 0.028},
    {"name": "purple_can",   "prompt": "purple cylinder","kind": "cylinder","radius": 0.030, "height": 0.090, "color": [0.58, 0.22, 0.78], "z0": 0.045},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated Paper Ablation Benchmark in Isaac Sim.")
    parser.add_argument("--trials", type=int, default=30, help="Total number of randomized camera + object trials.")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8000/plan_pick")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    return parser.parse_args()


def look_at_quaternion_wxyz(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(right) < 1e-6 else right / np.linalg.norm(right)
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


def move_smooth(world, robot, ArticulationAction, q_start: np.ndarray, q_end: np.ndarray, steps: int = 45):
    ctrl = robot.get_articulation_controller()
    for i in range(1, steps + 1):
        t = 0.5 * (1.0 - math.cos(math.pi * i / float(steps)))
        q_cmd = (1.0 - t) * q_start + t * q_end
        ctrl.apply_action(ArticulationAction(joint_positions=q_cmd))
        world.step(render=True)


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
    from pxr import PhysxSchema, UsdPhysics, UsdShade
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

    # Spawn all 6 objects (park inactive ones off-table during each 3-object cluttered scene)
    obj_prims = {}
    for i, spec in enumerate(OBJECT_CATALOG):
        park = np.array([-3.0, -3.0 + i * 0.5, spec["z0"]])
        if spec["kind"] == "box":
            prim = world.scene.add(
                DynamicCuboid(
                    prim_path=f"/World/Obj_{spec['name']}",
                    name=spec["name"],
                    position=park,
                    scale=np.array(spec["scale"]),
                    color=np.array(spec["color"]),
                    mass=0.12,
                    physics_material=grip_material,
                )
            )
        else:
            prim = world.scene.add(
                DynamicCylinder(
                    prim_path=f"/World/Obj_{spec['name']}",
                    name=spec["name"],
                    position=park,
                    radius=spec["radius"],
                    height=spec["height"],
                    color=np.array(spec["color"]),
                    mass=0.12,
                    physics_material=grip_material,
                )
            )
        obj_prims[spec["name"]] = prim

    camera = Camera(prim_path="/World/BenchCamera", resolution=(args.width, args.height))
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

    ag_idx = {}
    if all(
        n in dof_names
        for n in (
            "finger1_inner_knuckle_joint",
            "finger1_finger_tip_joint",
            "finger2_inner_knuckle_joint",
            "finger2_finger_tip_joint",
        )
    ):
        ag_idx = {
            "k1": dof_names.index("finger1_inner_knuckle_joint"),
            "t1": dof_names.index("finger1_finger_tip_joint"),
            "k2": dof_names.index("finger2_inner_knuckle_joint"),
            "t2": dof_names.index("finger2_finger_tip_joint"),
        }

    def apply_ag145(q_cmd: np.ndarray) -> None:
        q_eff = q_cmd.copy()
        if ag_idx:
            q_meas = robot.get_joint_positions()
            for k_i, t_i in ((ag_idx["k1"], ag_idx["t1"]), (ag_idx["k2"], ag_idx["t2"])):
                bias = 0.035 if float(q_cmd[k_i]) < float(q_meas[k_i]) - 0.02 else 0.0
                q_eff[t_i] = float(np.clip(float(q_meas[k_i]) + bias, -0.04, 1.04))
        robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_eff))

    def move_ag145(q0: np.ndarray, q1: np.ndarray, steps: int) -> None:
        for i in range(1, steps + 1):
            t = 0.5 * (1.0 - math.cos(math.pi * (i / float(steps))))
            apply_ag145((1.0 - t) * q0 + t * q1)
            world.step(render=True)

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

    cam_prim = stage.GetPrimAtPath("/World/BenchCamera")
    usd_cam = UsdGeom.Camera(cam_prim)
    horiz_aperture_mm = 20.955
    usd_cam.GetHorizontalApertureAttr().Set(horiz_aperture_mm)
    usd_cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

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

    j1_idx, j2_idx, j3_idx = dof_names.index("j1"), dof_names.index("j2"), dof_names.index("j3")
    look_target = np.array([0.25, 0.0, 0.16], dtype=np.float64)

    records = []
    print(f"\n========== Paper Ablation Benchmark ({args.trials} randomized Open-Vocab trials) ==========", flush=True)

    for trial in range(args.trials):
        # 1. Pick 3 distinct objects from the 6-object catalog; first one is the target
        chosen = rng.choice(len(OBJECT_CATALOG), size=3, replace=False)
        target_spec = OBJECT_CATALOG[chosen[0]]
        target_name = target_spec["name"]
        target_prompt = target_spec["prompt"]

        # Park all objects far away first
        for i, spec in enumerate(OBJECT_CATALOG):
            p = obj_prims[spec["name"]]
            p.set_world_pose(position=np.array([-3.0, -3.0 + i * 0.5, spec["z0"]]), orientation=np.array([1.0, 0.0, 0.0, 0.0]))
            p.set_linear_velocity(np.zeros(3))
            p.set_angular_velocity(np.zeros(3))

        # Place the 3 active objects at well-separated random tabletop slots (min 14cm apart)
        placed_xy = []
        for idx_c in chosen:
            spec = OBJECT_CATALOG[idx_c]
            for _ in range(50):
                ox = float(rng.uniform(0.32, 0.52))
                oy = float(rng.uniform(-0.18, 0.18))
                if all(math.hypot(ox - px, oy - py) >= 0.14 for px, py in placed_xy):
                    placed_xy.append((ox, oy))
                    obj_prims[spec["name"]].set_world_pose(
                        position=np.array([ox, oy, spec["z0"]]),
                        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                    )
                    break

        robot.set_joint_positions(q_obs)
        robot.set_joint_velocities(np.zeros(len(dof_names), dtype=np.float32))
        for _ in range(20):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_obs))
            world.step(render=True)

        # 2. Randomize unknown camera pose & focal length (avoid strict Az=0 degenerate ray)
        side = -1.0 if rng.random() < 0.5 else 1.0
        azim_deg = float(side * rng.uniform(20.0, 75.0))
        elev_deg = float(rng.uniform(24.0, 52.0))
        dist = float(rng.uniform(1.08, 1.38))
        focal_mm = float(rng.uniform(17.5, 25.0))
        gt_focal_px = focal_mm / horiz_aperture_mm * args.width

        cam_pos = look_target + np.array([
            dist * math.cos(math.radians(elev_deg)) * math.cos(math.radians(azim_deg)),
            dist * math.cos(math.radians(elev_deg)) * math.sin(math.radians(azim_deg)),
            dist * math.sin(math.radians(elev_deg)),
        ])
        cam_quat = look_at_quaternion_wxyz(cam_pos, look_target)
        camera.set_world_pose(position=cam_pos, orientation=cam_quat, camera_axes="usd")
        usd_cam.GetFocalLengthAttr().Set(focal_mm)
        dome.GetIntensityAttr().Set(float(rng.uniform(700.0, 1150.0)))

        for _ in range(10):
            robot.get_articulation_controller().apply_action(ArticulationAction(joint_positions=q_obs))
            world.step(render=True)

        rgb = camera.get_rgba()[:, :, :3].astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")

        q_curr = robot.get_joint_positions()
        joint_map = {n: float(q_curr[i]) for i, n in enumerate(dof_names)}
        gt_pos, _ = obj_prims[target_name].get_world_pose()
        gt_pos = np.asarray(gt_pos, dtype=np.float64)
        init_z = float(gt_pos[2])

        meta = {
            "joint_map": joint_map,
            "target_object": target_prompt,  # Pure natural language prompt!
            "gt_target_pos_base": gt_pos.tolist(),
        }
        resp = post_rgb_to_server(args.server_url, buf.getvalue(), meta)
        if not resp.get("ok"):
            print(f"[{trial + 1:02d}/{args.trials}] PROMPT='{target_prompt}' -> PLAN FAIL: {resp.get('error')}", flush=True)
            records.append({"trial": trial + 1, "prompt": target_prompt, "success": False, "plan_ok": False})
            continue

        # 3. Execute pick with safe high-transit if j1 rotates across workspace
        q_pre = dict_to_q(resp["q_pregrasp"], grip_open_rad=0.55)
        q_grp_open = dict_to_q(resp["q_grasp"], grip_open_rad=0.55)
        q_grp_closed = dict_to_q(resp["q_grasp"], grip_open_rad=0.0)
        q_lft_closed = dict_to_q(resp["q_lift"], grip_open_rad=0.0)

        if abs(float(q_pre[j1_idx] - q_curr[j1_idx])) > 0.9:
            q_up = q_curr.copy()
            q_up[j2_idx], q_up[j3_idx] = -1.65, 0.70
            q_rot = q_pre.copy()
            q_rot[j2_idx], q_rot[j3_idx] = -1.65, 0.70
            move_ag145(q_curr, q_up, steps=30)
            move_ag145(q_up, q_rot, steps=55)
            q_start_pre = q_rot
        else:
            q_start_pre = q_curr

        move_ag145(q_start_pre, q_pre, steps=50)
        move_ag145(q_pre, q_grp_open, steps=45)
        for _ in range(10):
            apply_ag145(q_grp_open)
            world.step(render=True)
        move_ag145(q_grp_open, q_grp_closed, steps=55)
        for _ in range(25):
            apply_ag145(q_grp_closed)
            world.step(render=True)
        move_ag145(q_grp_closed, q_lft_closed, steps=60)
        for _ in range(15):
            apply_ag145(q_lft_closed)
            world.step(render=True)

        final_pos, _ = obj_prims[target_name].get_world_pose()
        lifted_cm = (float(final_pos[2]) - init_z) * 100.0
        xy_drift_cm = math.hypot(float(final_pos[0]) - float(gt_pos[0]), float(final_pos[1]) - float(gt_pos[1])) * 100.0
        ok = (8.0 <= lifted_cm <= 35.0) and (xy_drift_cm <= 25.0)

        raw_f_err = abs(resp["raw_focal_px"] - gt_focal_px) / gt_focal_px * 100.0
        our_f_err = abs(resp["est_focal_px"] - gt_focal_px) / gt_focal_px * 100.0

        rec = {
            "trial": trial + 1,
            "prompt": target_prompt,
            "det_backend": resp.get("det_backend"),
            "det_score": round(resp.get("det_score", 0.0), 3),
            "azim_deg": round(azim_deg, 1),
            "elev_deg": round(elev_deg, 1),
            "focal_mm": round(focal_mm, 1),
            "raw_focal_err_pct": round(raw_f_err, 2),
            "ours_focal_err_pct": round(our_f_err, 2),
            "raw_baseline_err_cm": round(resp.get("raw_baseline_err_cm", float("nan")), 2),
            "global_aligned_err_cm": round(resp.get("global_aligned_err_cm", float("nan")), 2),
            "ours_3d_err_cm": round(resp.get("grasp_pos_err_cm", float("nan")), 2),
            "ours_xy_err_cm": round(resp.get("grasp_xy_err_cm", float("nan")), 2),
            "lifted_cm": round(lifted_cm, 2),
            "success": ok,
            "plan_ok": True,
        }
        records.append(rec)
        print(
            f"[{trial + 1:02d}/{args.trials}] '{target_prompt:15s}' ({rec['det_backend']}, {rec['det_score']:.2f}) | "
            f"{'OK  ' if ok else 'FAIL'} (+{lifted_cm:4.1f}cm) | "
            f"3D err: Raw {rec['raw_baseline_err_cm']:5.1f} -> Glob {rec['global_aligned_err_cm']:4.1f} -> Ours {rec['ours_3d_err_cm']:4.1f}cm",
            flush=True,
        )

    # Aggregate statistics & write Paper Markdown Table
    valid = [r for r in records if r.get("plan_ok")]
    succ = sum(1 for r in records if r.get("success"))
    rate = 100.0 * succ / max(1, len(records))

    def mean_std(key: str):
        vals = [r[key] for r in valid if key in r and not math.isnan(r[key])]
        if not vals:
            return float("nan"), float("nan")
        return float(np.mean(vals)), float(np.std(vals))

    rf_m, rf_s = mean_std("raw_focal_err_pct")
    of_m, of_s = mean_std("ours_focal_err_pct")
    rb_m, rb_s = mean_std("raw_baseline_err_cm")
    ga_m, ga_s = mean_std("global_aligned_err_cm")
    o3_m, o3_s = mean_std("ours_3d_err_cm")
    ox_m, ox_s = mean_std("ours_xy_err_cm")

    out_dir = REPO_ROOT / "outputs" / "paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "trials": len(records),
        "plan_ok": len(valid),
        "successes": succ,
        "success_rate_pct": round(rate, 2),
        "raw_focal_err_pct": [round(rf_m, 2), round(rf_s, 2)],
        "ours_focal_err_pct": [round(of_m, 2), round(of_s, 2)],
        "raw_baseline_err_cm": [round(rb_m, 2), round(rb_s, 2)],
        "global_aligned_err_cm": [round(ga_m, 2), round(ga_s, 2)],
        "ours_3d_err_cm": [round(o3_m, 2), round(o3_s, 2)],
        "ours_xy_err_cm": [round(ox_m, 2), round(ox_s, 2)],
        "records": records,
    }
    (out_dir / "ablation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = (
        f"# Uncalibrated Single-RGB Zero-Shot Picking Ablation ({len(records)} Randomized Open-Vocab Trials)\n\n"
        "| Method | Focal Err (%) | Object 3D Err (cm) | Object XY Err (cm) | Picking Success |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| Raw DepthPro2-L (Uncalibrated) | {rf_m:.2f} ± {rf_s:.2f} | {rb_m:.2f} ± {rb_s:.2f} | — | — |\n"
        f"| + Robot-Anchored Global Depth Alignment | {of_m:.2f} ± {of_s:.2f} | {ga_m:.2f} ± {ga_s:.2f} | — | — |\n"
        f"| **Ours Full (Coupled BA + Local Table/Contact Fusion + Open-Vocab)** | **{of_m:.2f} ± {of_s:.2f}** | **{o3_m:.2f} ± {o3_s:.2f}** | **{ox_m:.2f} ± {ox_s:.2f}** | **{succ}/{len(records)} ({rate:.1f}%)** |\n"
    )
    (out_dir / "ablation_table.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
