"""Real-World Fairino FR3 + DH 105-145 + USB Webcam Zero-Shot Uncalibrated Picking Client.

Works with ANY uncalibrated USB webcam or smartphone photo placed anywhere around the FR3!
Two safety modes:
  1. Dry-Run Verification (default, 100% safe — robot does NOT move):
       python real/fr3_webcam_pick_client.py --image real_desk.jpg --joints "163,-66,77,-106,-86,15" --prompt "red mug"
       python real/fr3_webcam_pick_client.py --camera 0 --robot-ip 192.168.58.2 --prompt "blue bottle"
  2. Live Execution (--execute, with strict workspace safety box + interactive [y/N] confirmation):
       python real/fr3_webcam_pick_client.py --camera 0 --robot-ip 192.168.58.2 --prompt "red mug" --execute
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import urllib.request
from typing import Dict, List, Optional

import cv2
import numpy as np


# Conservative tabletop safety workspace in FR3 base_link frame (meters)
SAFE_X = (0.18, 0.65)
SAFE_Y = (-0.36, 0.36)
SAFE_Z = (0.022, 0.35)


def post_image_to_plan_pick(server_url: str, image_bgr: np.ndarray, joint_map: Dict[str, float], prompt: str) -> dict:
    ok, enc = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    png_bytes = enc.tobytes()

    boundary = "----RealFR3PickBoundary7MA4YWxkTrZu0gW"
    meta_json = json.dumps({"joint_map": joint_map, "target_object": prompt}).encode("utf-8")

    body = io.BytesIO()
    body.write(f"--{boundary}\r\n".encode("ascii"))
    body.write(b'Content-Disposition: form-data; name="metadata"\r\n\r\n')
    body.write(meta_json)
    body.write(b"\r\n")
    body.write(f"--{boundary}\r\n".encode("ascii"))
    body.write(b'Content-Disposition: form-data; name="image"; filename="webcam.png"\r\n')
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


def check_safety_bounds(grasp_xyz: List[float]) -> tuple[bool, str]:
    x, y, z = grasp_xyz
    if not (SAFE_X[0] <= x <= SAFE_X[1]):
        return False, f"X={x:.3f}m outside safe range {SAFE_X}"
    if not (SAFE_Y[0] <= y <= SAFE_Y[1]):
        return False, f"Y={y:.3f}m outside safe range {SAFE_Y}"
    if not (SAFE_Z[0] <= z <= SAFE_Z[1]):
        return False, f"Z={z:.3f}m outside safe range {SAFE_Z}"
    return True, "OK"


def connect_fairino_sdk(robot_ip: str):
    """Connect to real Fairino FR3 via official Fairino Python SDK (`fairino.Robot.RPC`)."""
    try:
        from fairino import Robot  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Fairino Python SDK (`fairino`) is not installed. "
            "Install it from FAIR-INNOVATION/fairino-python-sdk or run in --dry-run mode with --joints."
        ) from exc
    return Robot.RPC(robot_ip)


def read_joints_from_fr3(fr3_rpc) -> Dict[str, float]:
    """Read actual FR3 joint angles (degrees from SDK -> radians for URDF kinematics)."""
    ret = fr3_rpc.GetActualJointPosDegree()
    # Fairino SDK returns (err_code, [j1_deg..j6_deg])
    err, degs = ret[0], ret[1]
    if err != 0:
        raise RuntimeError(f"FR3 GetActualJointPosDegree failed with code {err}")
    return {
        f"j{i + 1}": math.radians(float(degs[i]))
        for i in range(6)
    } | {"finger1_joint": 0.55}


def execute_pick_on_fr3(fr3_rpc, resp: dict, speed_pct: float = 20.0) -> None:
    """Safely execute Pre-Grasp -> Descend -> Close DH Gripper -> Lift on real Fairino FR3."""
    def to_deg_list(q_dict: dict) -> List[float]:
        return [math.degrees(float(q_dict[f"j{i + 1}"])) for i in range(6)]

    q_pre_deg = to_deg_list(resp["q_pregrasp"])
    q_grp_deg = to_deg_list(resp["q_grasp"])
    q_lft_deg = to_deg_list(resp["q_lift"])

    print(f"[FR3] Opening DH 105-145 gripper (100%)...")
    try:
        fr3_rpc.MoveGripper(1, 100, 50, 50, 10000, 0)
    except Exception as exc:
        print(f"[FR3] Warning: MoveGripper open skipped ({exc})")

    print(f"[FR3] Moving to Pre-Grasp (speed={speed_pct}%): {[round(v, 1) for v in q_pre_deg]}")
    fr3_rpc.MoveJ(joint_pos=q_pre_deg, tool=0, user=0, vel=speed_pct)

    print(f"[FR3] Descending to Grasp (speed={speed_pct * 0.6:.0f}%): {[round(v, 1) for v in q_grp_deg]}")
    fr3_rpc.MoveJ(joint_pos=q_grp_deg, tool=0, user=0, vel=speed_pct * 0.6)

    print("[FR3] Closing DH 105-145 gripper...")
    try:
        fr3_rpc.MoveGripper(1, 0, 40, 60, 10000, 0)
    except Exception as exc:
        print(f"[FR3] Warning: MoveGripper close skipped ({exc})")

    print(f"[FR3] Lifting object (speed={speed_pct * 0.8:.0f}%): {[round(v, 1) for v in q_lft_deg]}")
    fr3_rpc.MoveJ(joint_pos=q_lft_deg, tool=0, user=0, vel=speed_pct * 0.8)
    print("[FR3] Pick sequence complete!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Fairino FR3 + USB Webcam Uncalibrated Picking Client.")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8000/plan_pick")
    parser.add_argument("--prompt", type=str, required=True, help="Natural language target object (e.g., 'red mug', 'blue bottle').")
    parser.add_argument("--image", type=str, default=None, help="Path to a real webcam/phone image (offline test).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV USB webcam index (used if --image is omitted).")
    parser.add_argument("--robot-ip", type=str, default=None, help="Fairino FR3 controller IP (e.g., 192.168.58.2).")
    parser.add_argument("--joints", type=str, default=None, help="Manual FR3 joint angles in DEGREES: 'j1,j2,j3,j4,j5,j6'.")
    parser.add_argument("--execute", action="store_true", help="Actually move the real FR3 robot (requires --robot-ip & [y/N] confirmation).")
    parser.add_argument("--speed", type=float, default=20.0, help="FR3 MoveJ speed percentage (default safe 20%).")
    args = parser.parse_args()

    # 1. Acquire single RGB image (photo file or live USB webcam)
    if args.image:
        img_bgr = cv2.imread(args.image)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open USB camera index {args.camera}")
        # Warm up auto-exposure for 10 frames
        img_bgr = None
        for _ in range(10):
            ok, frame = cap.read()
            if ok:
                img_bgr = frame
        cap.release()
        if img_bgr is None:
            raise RuntimeError("Failed to capture frame from USB webcam.")

    # 2. Read FR3 joint angles (from real robot RPC or CLI --joints)
    fr3_rpc = None
    if args.robot_ip:
        fr3_rpc = connect_fairino_sdk(args.robot_ip)
        joint_map = read_joints_from_fr3(fr3_rpc)
        print(f"[Client] Read live FR3 joints (rad): { {k: round(v, 3) for k, v in joint_map.items() if k.startswith('j')} }")
    elif args.joints:
        vals = [float(x.strip()) for x in args.joints.split(",")]
        if len(vals) != 6:
            raise ValueError("--joints must have exactly 6 comma-separated angles in degrees.")
        joint_map = {f"j{i + 1}": math.radians(vals[i]) for i in range(6)}
        joint_map["finger1_joint"] = 0.55
    else:
        raise ValueError("Provide either --robot-ip (live FR3) or --joints 'j1,j2,j3,j4,j5,j6' (dry-run test).")

    # 3. Query WSL2 Uncalibrated DepthPro2 + GroundingDINO + SAM server
    print(f"[Client] Sending single uncalibrated RGB ({img_bgr.shape[1]}x{img_bgr.shape[0]}) -> {args.server_url} | prompt='{args.prompt}'")
    resp = post_image_to_plan_pick(args.server_url, img_bgr, joint_map, args.prompt)
    if not resp.get("ok"):
        print(f"[Client] Plan FAILED: {resp.get('error')}")
        return

    grasp_xyz = resp["grasp_pos_base"]
    safe, reason = check_safety_bounds(grasp_xyz)
    print("\n================ Real FR3 Single-RGB Pick Plan ================")
    print(f"  Detector         : {resp.get('det_backend')} (score={resp.get('det_score', 0):.2f})")
    print(f"  Est Focal Length : {resp['est_focal_px']:.1f} px | Reproj RMSE: {resp['reproj_rmse_px']:.2f} px")
    print(f"  Grasp XYZ (base) : [{grasp_xyz[0]:.3f}, {grasp_xyz[1]:.3f}, {grasp_xyz[2]:.3f}] m")
    print(f"  IK Error         : {resp['ik_err_mm']:.2f} mm")
    print(f"  Safety Check     : {'PASS' if safe else 'BLOCKED'} ({reason})")
    print(f"  Debug Overlay    : {resp.get('vis_path')}")
    print("===============================================================\n")

    if not args.execute:
        print("[Dry-Run] Robot motion disabled. Inspect the debug overlay image above to verify calibration alignment!")
        return

    if fr3_rpc is None:
        raise RuntimeError("--execute requires --robot-ip to command the real Fairino FR3.")
    if not safe:
        print(f"[Safety] Refusing to execute unsafe grasp pose: {reason}")
        return
    if resp["reproj_rmse_px"] > 15.0:
        print(f"[Safety] Refusing to execute: high calibration reprojection error ({resp['reproj_rmse_px']:.1f}px > 15px).")
        return

    ans = input("Execute this pick on the REAL Fairino FR3 robot? [y/N]: ").strip().lower()
    if ans == "y":
        execute_pick_on_fr3(fr3_rpc, resp, speed_pct=args.speed)
    else:
        print("[Client] Execution cancelled by user.")


if __name__ == "__main__":
    main()
