# Drop-and-Pick: Zero-Shot Uncalibrated Single-RGB Robotic Picking

**Robot-Anchored Joint Camera and Metric Depth Alignment for Single-Image Open-Vocabulary Robotic Picking**

Drop-and-Pick enables a 6-DoF robot arm (**Fairino FR3** + **DH-Robotics AG-145** 4-bar parallel gripper) to localize and physically pick arbitrary language-specified objects from a **single pure-RGB image** captured by an external Eye-to-Hand camera with **unknown position, unknown orientation, unknown focal length, and no depth sensor**.

<p align="center">
  <img src="media/demo_multi_angle_picking.gif" alt="Drop-and-Pick Multi-Angle Uncalibrated Single-RGB Picking Demo" width="680"/>
</p>
<p align="center">
  <em>100% Pure-RGB Uncalibrated Single-Shot Picking across diverse unknown viewpoints &amp; focal lengths (NVIDIA Isaac Sim 5.1, Fairino FR3 + DH AG-145).</em>
</p>

### Per-Angle Demo Clips
| Viewpoint | Target | Clip |
|---|---|---|
| Angle 1: Front-Left Wide (`-55°`, `18mm`) | `red_cube` | [pick_angle_01_red_cube.gif](media/pick_angle_01_red_cube.gif) |
| Angle 2: Front-Center (`0°`, `21mm`, PCA Yaw) | `green_box` | [pick_angle_02_green_box.gif](media/pick_angle_02_green_box.gif) |
| Angle 3: Front-Right Narrow (`+55°`, `25mm`) | `red_cube` | [pick_angle_03_red_cube.gif](media/pick_angle_03_red_cube.gif) |
| Angle 4: High Oblique Left (`-30°`, `20mm`, PCA Yaw) | `green_box` | [pick_angle_04_green_box.gif](media/pick_angle_04_green_box.gif) |
| Angle 5: Low Side-Right (`+75°`, `23° elev`, `19mm`) | `red_cube` | [pick_angle_05_red_cube.gif](media/pick_angle_05_red_cube.gif) |
| Angle 6: Side-Left (`-72°`, `22mm`, `4.7mm` XY err) | `blue_can` | [pick_angle_06_blue_can.gif](media/pick_angle_06_blue_can.gif) |

---

## Key Components

1. **Sim-to-Real Pure-RGB Robot Keypoint Detector (`perception/robot_keypoint_net.py`)**
   - `ResNet34-FPN + DSNT` predicting 12 canonical FR3 + DH AG-145 keypoints (`~4 ms`), trained with pixel-exact mask-composited domain randomization (`sim/collect_fr3_sim2real_dataset.py`, `scripts/train_robot_kp_net.py`).
2. **Fast URDF + STL Visible Robot Mesh Surface Renderer (`perception/robot_surface_renderer.py`)**
   - Backface-culled Z-buffer surface depth renderer (`~3.1 ms` CPU) eliminating the `+3.7–6.5 cm` link-radius bias of sparse joint-center depth anchoring.
3. **Ray-Coupled 2D–3D Robot–Table Bundle Adjustment (`perception/robot_anchored_calibrator.py`)**
   - Jointly optimizes camera focal length $f$, 6-DoF extrinsics $(R, t)$, and affine metric depth alignment $(\alpha, \beta)$ initialized from `DepthPro2-L` + `DepthPro2-focal`, using dense robot mesh surface anchors and ray-coupled tabletop flatness residuals to resolve the Dolly-Zoom gauge ambiguity.
   - Includes exact Jacobian SVD rank/condition-number diagnostics and modular baselines (`coupled`, `sequential`, `dream_pnp`, `p4pf_2d`).
4. **Zero-Heuristic Point-Cloud PCA Grasp & Uncertainty-Aware Fusion (`perception/robot_anchored_calibrator.py`, `perception/fr3_kinematics.py`)**
   - Lifts SAM open-vocabulary object masks (`perception/open_vocab_detector.py`, `GroundingDINO-tiny + SAM-ViT-Base`) via Local Table-Relative Depth Anchoring, estimates object dimensions, adaptive grasp height, and 2D PCA grasp yaw (`j6`), and fuses depth vs. bottom-contact ray-plane estimates via analytical inverse-variance weighting.
5. **Simulation & Real-Robot Clients (`sim/`, `real/`)**
   - NVIDIA Isaac Sim 5.1 multi-angle picking (`sim/isaacsim_uncalibrated_pick.py`) and 30-trial Open-Vocab ablation benchmark (`sim/isaacsim_paper_benchmark.py`) with exact FR3 + DH AG-145 URDF (`assets/fr3_dh145/`).
   - Safety-guarded Fairino FR3 RPC + USB webcam client (`real/fr3_webcam_pick_client.py`, `--dry-run` default).

---

## Experimental Highlights (Real DH AG-145 Kinematics, Isaac Sim 5.1)

### 30-Trial Randomized Open-Vocabulary Ablation (`outputs/paper/ablation_results.json`)
| Method | Focal Err (%) | 3D Mean (cm) | 3D Median (cm) | Pick Success |
|---|---:|---:|---:|---:|
| Raw `DepthPro2-L` (Uncalib.) | `6.93 ± 3.12` | `22.22 ± 10.20` | `22.02` | — |
| + Global Robot-Anchored Align. | `6.66 ± 3.66` | `6.55 ± 7.28` | `3.13` | — |
| **Ours Full (All 30 trials)** | **`6.66 ± 3.66`** | **`5.59 ± 7.56`** | **`2.10`** (`10.5×`) | **22/30 (73.3%)** |
| **Ours (Det.-Conditioned, N=24)** | `6.82 ± 3.86` | **`2.05 ± 1.10`** | **`1.68`** (`12.3×`) | **22/24 (91.7%)** |

- **6-Angle Extreme Viewpoint Stress Test (`outputs/server/pick_summary.json`):** `5/6 (83.3%)` physical picking success across `Az ∈ [-72°, +75°], El ∈ [23°, 54°], f ∈ [18, 25] mm`; best single-view accuracy **`0.22%` focal error**, **`0.74°` rotation**, **`1.33 cm` camera translation**, and **`4.7 mm` XY grasp error** (Angle 6, `blue_can`).
- **Phase A Theory & Focal-Perturbation Stress Test (`outputs/paper/phase_a_theory_results.json`):** Under `±35%–±50%` initial focal-length perturbation, Ray-Coupled Mesh+Table BA reduces recovered focal and translation errors by **32% vs. Sequential BA** and **59–61% vs. DREAM-style fixed-focal PnP**.

---

## Repository Structure

```text
zeroshot-picking/
├── assets/README.md          # Instructions to build Fairino FR3 + DH AG-145 URDF locally
├── media/                    # Multi-angle picking showcase GIFs (GitHub-ready < 10 MB)
├── perception/               # Kinematics, KeypointNet, SurfaceRenderer, Coupled BA, Open-Vocab
├── server/                   # FastAPI inference & pick-planning server (6.17 GB VRAM)
├── sim/                      # NVIDIA Isaac Sim 5.1 data collector, multi-angle pick, benchmark
├── real/                     # Fairino FR3 RPC + external webcam client (--dry-run / --execute)
├── scripts/                  # URDF builder, KeypointNet trainer, Phase A theory evaluator
└── outputs/                  # Quantitative ablation, Phase A theory, and multi-angle results
```

---

## Third-Party Models & Assets Notice

- **Monocular Depth:** Uses Apple `DepthPro2-L` and `DepthPro2-focal` (subject to Apple's research/non-commercial model license; weights are downloaded automatically from Hugging Face and not redistributed here).
- **Open-Vocabulary Detection & Segmentation:** Uses `IDEA-Research/grounding-dino-tiny` and `facebook/sam-vit-base`.
- **Robot CAD Meshes:** Fairino FR3 (`FAIR-INNOVATION/frcobot_ros2`) and DH-Robotics AG-145 meshes are excluded from this repository; see `assets/README.md` to assemble the URDF locally.

---

## Quick Start

1. **Start Perception Server (WSL2 / Linux GPU, `zeroshot-picking` env):**
   ```bash
   python server/depthpro2_server.py --model apple/DepthPro2-L --kp-ckpt checkpoints/fr3_kp_sim2real.pt --port 8000
   ```
2. **Run Multi-Angle Picking in Isaac Sim 5.1 (Windows `isaacsim` env):**
   ```powershell
   python sim/isaacsim_uncalibrated_pick.py --multi-angle --save-gif
   ```
3. **Run 30-Trial Open-Vocab Benchmark:**
   ```powershell
   python sim/isaacsim_paper_benchmark.py --trials 30 --headless
   ```
4. **Run Phase A Theory & Focal-Perturbation Evaluation:**
   ```bash
   python scripts/eval_phase_a_theory.py
   ```
