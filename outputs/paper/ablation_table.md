# Uncalibrated Single-RGB Zero-Shot Picking Ablation (30 Randomized Open-Vocab Trials)

| Method | Focal Err (%) | Object 3D Err (cm) | Object XY Err (cm) | Picking Success |
|---|---:|---:|---:|---:|
| Raw DepthPro2-L (Uncalibrated) | 6.93 ± 3.12 | 22.22 ± 10.20 | — | — |
| + Robot-Anchored Global Depth Alignment | 6.66 ± 3.66 | 6.55 ± 7.28 | — | — |
| **Ours Full (Coupled BA + Local Table/Contact Fusion + Open-Vocab)** | **6.66 ± 3.66** | **5.59 ± 7.56** | **5.53 ± 7.58** | **22/30 (73.3%)** |
