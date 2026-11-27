"""Train Sim-to-Real Pure-RGB FR3 + DH 105-145 Keypoint Detector on RTX 4090.

Sim-to-Real Domain Randomization Augmentations (--sim2real):
  1. Online Background Compositing: swaps simulation background with random cluttered
     procedural textures OR real lab photos dropped into `data/real_backgrounds/`!
  2. Photometric Realism: brightness, contrast, color temperature, shadows/vignette,
     Gaussian blur, sensor noise, JPEG compression artifacts.
  3. Geometric & Occlusion Robustness: random scale/crop/shift + Random Erasing
     (simulating real-world partial occlusion by objects/cables/hands).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as T

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perception.robot_keypoint_net import RobotKeypointNet


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_random_cluttered_bg(h: int, w: int, real_bg_paths: List[Path]) -> np.ndarray:
    """Generate a realistic cluttered background (real lab photo if available, else procedural clutter)."""
    if real_bg_paths and np.random.rand() < 0.70:
        p = real_bg_paths[np.random.randint(len(real_bg_paths))]
        bg = cv2.imread(str(p))
        if bg is not None:
            bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
            # Random crop & resize
            bh, bw = bg.shape[:2]
            scale = np.random.uniform(0.6, 1.0)
            ch, cw = max(32, int(bh * scale)), max(32, int(bw * scale))
            y0 = np.random.randint(0, max(1, bh - ch + 1))
            x0 = np.random.randint(0, max(1, bw - cw + 1))
            return cv2.resize(bg[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

    # Procedural domain-randomized lab background: gradient + random geometric clutter + noise
    c1 = np.random.randint(25, 225, size=3, dtype=np.int32)
    c2 = np.random.randint(25, 225, size=3, dtype=np.int32)
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w, 1)
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1, 1)
    mix = 0.5 * gx + 0.5 * gy if np.random.rand() < 0.5 else gy
    bg = np.clip(c1 * (1.0 - mix) + c2 * mix, 0, 255).astype(np.uint8)

    # Draw random rectangles, circles, lines (simulating desk items, cables, shelves)
    n_shapes = np.random.randint(8, 28)
    for _ in range(n_shapes):
        col = tuple(int(v) for v in np.random.randint(10, 245, size=3))
        kind = np.random.randint(0, 3)
        if kind == 0:
            x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
            x2, y2 = np.clip(x1 + np.random.randint(-140, 140), 0, w - 1), np.clip(y1 + np.random.randint(-120, 120), 0, h - 1)
            cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
        elif kind == 1:
            cx, cy = np.random.randint(0, w), np.random.randint(0, h)
            cv2.circle(bg, (cx, cy), np.random.randint(8, 65), col, -1)
        else:
            p1 = (np.random.randint(0, w), np.random.randint(0, h))
            p2 = (np.random.randint(0, w), np.random.randint(0, h))
            cv2.line(bg, p1, p2, col, np.random.randint(1, 8))

    if np.random.rand() < 0.5:
        bg = cv2.GaussianBlur(bg, (5, 5), sigmaX=np.random.uniform(0.5, 2.5))
    return bg


class FR3KeypointDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        samples: list,
        input_hw=(384, 512),
        augment: bool = True,
        sim2real: bool = False,
        real_bg_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.samples = samples
        self.in_h, self.in_w = input_hw
        self.augment = augment
        self.sim2real = sim2real
        self.real_bg_paths: List[Path] = []
        if real_bg_dir and real_bg_dir.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                self.real_bg_paths.extend(real_bg_dir.glob(ext))

        self.color_aug = T.Compose(
            [
                T.ColorJitter(brightness=0.40, contrast=0.40, saturation=0.35, hue=0.10),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.8))], p=0.30),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img_pil = Image.open(self.data_dir / s["image"]).convert("RGB")
        orig_w, orig_h = img_pil.size
        rgb = np.array(img_pil, copy=True)

        kps = np.array(s["keypoints_2d"], dtype=np.float32).copy()
        vis = np.array(s["keypoints_vis"], dtype=np.float32).copy()

        # 1. Sim-to-Real Online Background Replacement using exact robot mask
        if self.augment and self.sim2real and s.get("mask") and np.random.rand() < 0.75:
            mask_path = self.data_dir / s["mask"]
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None and mask.shape[:2] == (orig_h, orig_w):
                    bg = make_random_cluttered_bg(orig_h, orig_w, self.real_bg_paths)
                    # Slight edge feathering avoids synthetic cutout border artifacts
                    alpha = cv2.GaussianBlur((mask > 127).astype(np.float32), (3, 3), 0.7)[:, :, None]
                    rgb = np.clip(alpha * rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32), 0, 255).astype(np.uint8)

        # 2. Random Crop / Scale jitter (robust to webcam framing & zoom differences)
        if self.augment and self.sim2real and np.random.rand() < 0.55:
            scale = float(np.random.uniform(0.80, 1.0))
            cw, ch = int(orig_w * scale), int(orig_h * scale)
            x0 = np.random.randint(0, max(1, orig_w - cw + 1))
            y0 = np.random.randint(0, max(1, orig_h - ch + 1))
            rgb = rgb[y0:y0 + ch, x0:x0 + cw]
            kps[:, 0] = (kps[:, 0] - x0) * (orig_w / float(cw))
            kps[:, 1] = (kps[:, 1] - y0) * (orig_h / float(ch))
            in_b = (kps[:, 0] >= 2) & (kps[:, 0] < orig_w - 2) & (kps[:, 1] >= 2) & (kps[:, 1] < orig_h - 2)
            vis = vis * in_b.astype(np.float32)

        # Resize to network input resolution
        img_resized = Image.fromarray(rgb).resize((self.in_w, self.in_h), Image.BILINEAR)
        if self.augment:
            img_resized = self.color_aug(img_resized)

        # 3. Random JPEG compression artifact (real USB webcams often stream MJPEG!)
        if self.augment and self.sim2real and np.random.rand() < 0.35:
            buf = io.BytesIO()
            img_resized.save(buf, format="JPEG", quality=int(np.random.randint(45, 90)))
            buf.seek(0)
            img_resized = Image.open(buf).convert("RGB")

        arr = np.asarray(img_resized, dtype=np.float32) / 255.0

        # 4. Random shadow / illumination gradient + sensor noise + partial occlusion patch
        if self.augment and self.sim2real:
            if np.random.rand() < 0.40:
                gx = np.linspace(np.random.uniform(0.65, 1.15), np.random.uniform(0.65, 1.15), self.in_w, dtype=np.float32)
                gy = np.linspace(np.random.uniform(0.75, 1.15), np.random.uniform(0.75, 1.15), self.in_h, dtype=np.float32)
                arr = np.clip(arr * (gy[:, None, None] * gx[None, :, None]), 0.0, 1.0)
            if np.random.rand() < 0.45:
                arr = np.clip(arr + np.random.normal(0.0, np.random.uniform(0.01, 0.035), arr.shape).astype(np.float32), 0.0, 1.0)
            if np.random.rand() < 0.35:
                # Random erasing patch (simulates real-world partial occlusion)
                eh = np.random.randint(18, 65)
                ew = np.random.randint(18, 80)
                ey = np.random.randint(0, self.in_h - eh)
                ex = np.random.randint(0, self.in_w - ew)
                arr[ey:ey + eh, ex:ex + ew] = np.random.uniform(0.0, 1.0, size=(1, 1, 3)).astype(np.float32)
        elif self.augment and np.random.rand() < 0.3:
            arr = np.clip(arr + np.random.normal(0.0, 0.02, arr.shape).astype(np.float32), 0.0, 1.0)

        x = torch.from_numpy(arr).permute(2, 0, 1)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        x = (x - mean) / std

        kps_norm = np.stack([kps[:, 0] / orig_w, kps[:, 1] / orig_h], axis=-1)
        return x, torch.from_numpy(kps_norm), torch.from_numpy(vis), orig_w, orig_h


def make_gaussian_target(coords_norm: torch.Tensor, Hh: int, Wh: int, sigma_px: float = 2.5) -> torch.Tensor:
    B, K, _ = coords_norm.shape
    device = coords_norm.device
    ys = torch.linspace(0.5 / Hh, 1.0 - 0.5 / Hh, Hh, device=device).view(1, 1, Hh, 1)
    xs = torch.linspace(0.5 / Wh, 1.0 - 0.5 / Wh, Wh, device=device).view(1, 1, 1, Wh)
    cx = coords_norm[:, :, 0].view(B, K, 1, 1)
    cy = coords_norm[:, :, 1].view(B, K, 1, 1)
    sx = sigma_px / Wh
    sy = sigma_px / Hh
    g = torch.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
    g = g / (g.sum(dim=(-2, -1), keepdim=True) + 1e-8)
    return g


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FR3 + DH 105-145 RGB keypoint detector.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "fr3_sim2real_dataset"))
    parser.add_argument("--real-bg-dir", type=str, default=str(ROOT / "data" / "real_backgrounds"))
    parser.add_argument("--out-ckpt", type=str, default=str(ROOT / "checkpoints" / "fr3_kp_sim2real.pt"))
    parser.add_argument("--backbone", type=str, default="resnet34")
    parser.add_argument("--input-h", type=int, default=384)
    parser.add_argument("--input-w", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--sim2real", action="store_true", help="Enable aggressive Sim-to-Real background/lighting/occlusion DR.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    ann = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    kp_names = ann["keypoint_names"]
    samples = ann["samples"]
    if len(samples) < 20:
        raise RuntimeError(f"Not enough samples in {data_dir}: {len(samples)}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(samples))
    n_val = max(20, int(0.12 * len(samples)))
    val_samples = [samples[i] for i in perm[:n_val]]
    train_samples = [samples[i] for i in perm[n_val:]]

    input_hw = (args.input_h, args.input_w)
    real_bg_dir = Path(args.real_bg_dir)
    train_ds = FR3KeypointDataset(data_dir, train_samples, input_hw=input_hw, augment=True, sim2real=args.sim2real, real_bg_dir=real_bg_dir)
    val_ds = FR3KeypointDataset(data_dir, val_samples, input_hw=input_hw, augment=False, sim2real=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RobotKeypointNet(num_keypoints=len(kp_names), backbone_name=args.backbone, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_val_px = float("inf")

    print(
        f"[Train] {len(train_samples)} train / {len(val_samples)} val | sim2real={args.sim2real} "
        f"(real_bgs={len(train_ds.real_bg_paths)}) | backbone={args.backbone} | {input_hw} | epochs={args.epochs}",
        flush=True,
    )
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, kps_gt, vis_gt, _, _ in train_loader:
            x, kps_gt, vis_gt = x.to(device, non_blocking=True), kps_gt.to(device, non_blocking=True), vis_gt.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                coords_pred, vis_logits, hm_prob = model(x)
                coord_diff = F.smooth_l1_loss(coords_pred.float(), kps_gt, beta=0.01, reduction="none").sum(dim=-1)
                coord_loss = (coord_diff * vis_gt).sum() / (vis_gt.sum() + 1e-6)

                Hh, Wh = hm_prob.shape[-2:]
                target_hm = make_gaussian_target(kps_gt, Hh, Wh, sigma_px=2.5)
                kl = (target_hm * (torch.log(target_hm + 1e-8) - torch.log(hm_prob.float() + 1e-8))).sum(dim=(-2, -1))
                hm_loss = (kl * vis_gt).sum() / (vis_gt.sum() + 1e-6)

                vis_loss = F.binary_cross_entropy_with_logits(vis_logits.float(), vis_gt)
                loss = 10.0 * coord_loss + 1.0 * hm_loss + 0.2 * vis_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += float(loss.item()) * len(x)

        scheduler.step()
        train_loss /= len(train_samples)

        model.eval()
        px_errs = []
        with torch.inference_mode():
            for x, kps_gt, vis_gt, orig_w, orig_h in val_loader:
                x = x.to(device)
                coords_pred, _, _ = model(x)
                pred_np = coords_pred.cpu().numpy()
                gt_np = kps_gt.numpy()
                vis_np = vis_gt.numpy()
                du = (pred_np[:, :, 0] - gt_np[:, :, 0]) * orig_w.numpy()[:, None]
                dv = (pred_np[:, :, 1] - gt_np[:, :, 1]) * orig_h.numpy()[:, None]
                dist_px = np.sqrt(du**2 + dv**2)
                px_errs.extend(dist_px[vis_np > 0.5].tolist())

        mean_val_px = float(np.mean(px_errs)) if px_errs else float("inf")
        if mean_val_px < best_val_px:
            best_val_px = mean_val_px
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "keypoint_names": kp_names,
                    "input_size": list(input_hw),
                    "backbone_name": args.backbone,
                    "sim2real": args.sim2real,
                    "best_val_px": best_val_px,
                },
                out_ckpt,
            )

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
                f"val_err={mean_val_px:.2f}px (best={best_val_px:.2f}px)",
                flush=True,
            )

    print(
        f"[Train] Done in {time.perf_counter() - t_start:.1f}s! "
        f"Best Val 2D KP Error: {best_val_px:.2f} px -> {out_ckpt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
