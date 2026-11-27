"""Pure RGB 2D Robot Keypoint Detector (DREAM-style FPN + DSNT Soft-Argmax).

Takes a single uncalibrated RGB image and predicts 2D coordinates (u, v) +
visibility confidence for all 12 Fairino FR3 + DH 105-145 keypoints.
"""

from __future__ import annotations

from typing import List, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class RobotKeypointNet(nn.Module):
    """Lightweight FPN + DSNT Soft-Argmax keypoint detector for FR3 + DH 105-145."""

    def __init__(
        self,
        num_keypoints: int = 12,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.backbone_name = backbone_name

        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        chs = self.encoder.feature_info.channels()  # e.g., [64, 128, 256, 512] for resnet34

        # Top-down FPN decoder to 1/4 resolution
        self.lat4 = nn.Conv2d(chs[3], 256, kernel_size=1)
        self.lat3 = nn.Conv2d(chs[2], 256, kernel_size=1)
        self.lat2 = nn.Conv2d(chs[1], 128, kernel_size=1)
        self.lat1 = nn.Conv2d(chs[0], 128, kernel_size=1)

        self.smooth3 = ConvBNReLU(256, 256)
        self.smooth2 = ConvBNReLU(256 + 128, 128)
        self.smooth1 = ConvBNReLU(128 + 128, 128)

        self.hm_head = nn.Sequential(
            ConvBNReLU(128, 128),
            nn.Conv2d(128, num_keypoints, kernel_size=1),
        )
        # Global visibility / confidence head
        self.vis_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(chs[3], 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_keypoints),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Normalized RGB tensor (B, 3, H, W).

        Returns:
            coords_norm: (B, K, 2) normalized (x, y) coordinates in [0, 1].
            vis_logits: (B, K) visibility logits.
            heatmaps: (B, K, H/4, W/4) spatial probability maps (softmax).
        """
        c1, c2, c3, c4 = self.encoder(x)

        p4 = self.lat4(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(
            torch.cat([self.lat2(c2), F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)], dim=1)
        )
        p1 = self.smooth1(
            torch.cat([self.lat1(c1), F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)], dim=1)
        )

        hm_logits = self.hm_head(p1)  # (B, K, Hh, Wh)
        B, K, Hh, Wh = hm_logits.shape
        hm_prob = F.softmax(hm_logits.view(B, K, -1), dim=-1).view(B, K, Hh, Wh)

        # DSNT soft-argmax in normalized [0, 1] coordinates
        xs = torch.linspace(0.5 / Wh, 1.0 - 0.5 / Wh, Wh, device=x.device, dtype=x.dtype)
        ys = torch.linspace(0.5 / Hh, 1.0 - 0.5 / Hh, Hh, device=x.device, dtype=x.dtype)
        exp_x = (hm_prob.sum(dim=2) * xs.view(1, 1, Wh)).sum(dim=-1)
        exp_y = (hm_prob.sum(dim=3) * ys.view(1, 1, Hh)).sum(dim=-1)
        coords_norm = torch.stack([exp_x, exp_y], dim=-1)  # (B, K, 2)

        vis_logits = self.vis_head(c4)
        return coords_norm, vis_logits, hm_prob


def load_keypoint_detector(ckpt_path: str, device: torch.device) -> Tuple[RobotKeypointNet, List[str], Tuple[int, int]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    kp_names: List[str] = ckpt["keypoint_names"]
    input_size: Tuple[int, int] = tuple(ckpt["input_size"])  # (H, W)
    model = RobotKeypointNet(
        num_keypoints=len(kp_names),
        backbone_name=ckpt.get("backbone_name", "resnet34"),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    return model, kp_names, input_size
