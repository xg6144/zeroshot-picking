"""Open-Vocabulary Zero-Shot Object Detection + Segmentation (GroundingDINO + SAM).

Replaces hardcoded HSV color thresholds with natural language text prompts
(e.g., "red cube", "blue cylinder", "green box", "yellow mug", "soup can")
using Hugging Face `transformers` native PyTorch models (zero C++ ops required).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor


# Friendly text prompt mapping for benchmark object names (arbitrary free-text prompts also work directly!)
DEFAULT_PROMPT_MAP = {
    "red_cube": "red cube",
    "green_box": "green box",
    "blue_can": "blue cylinder",
    "yellow_mug": "yellow mug",
    "cracker_box": "cracker box",
    "soup_can": "soup can",
    "mustard_bottle": "yellow bottle",
    "banana": "yellow banana",
}


@dataclass
class OpenVocabDetection:
    prompt: str
    score: float
    box_xyxy: np.ndarray        # (4,) [x1, y1, x2, y2]
    centroid_uv: Tuple[float, float]
    mask: np.ndarray            # (H, W) uint8 binary {0, 1}
    detect_ms: float
    seg_ms: float


class OpenVocabSegmenter:
    """Zero-shot text-prompted detector (GroundingDINO-tiny) + mask segmenter (SAM-ViT-Base)."""

    def __init__(
        self,
        det_model_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_model_id: str = "facebook/sam-vit-base",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.det_model_id = det_model_id
        self.sam_model_id = sam_model_id

        t0 = time.perf_counter()
        print(f"[OpenVocab] Loading {det_model_id} + {sam_model_id} on {self.device}...")
        self.det_processor = AutoProcessor.from_pretrained(det_model_id)
        self.det_model = AutoModelForZeroShotObjectDetection.from_pretrained(det_model_id).to(self.device).eval()

        self.sam_processor = SamProcessor.from_pretrained(sam_model_id)
        self.sam_model = SamModel.from_pretrained(sam_model_id).to(self.device).eval()
        print(f"[OpenVocab] Ready in {time.perf_counter() - t0:.2f}s")

    @staticmethod
    def normalize_prompt(target_query: str) -> str:
        text = DEFAULT_PROMPT_MAP.get(target_query, target_query).strip().lower()
        # GroundingDINO expects lowercase text ending with a period
        if not text.endswith("."):
            text = text + "."
        return text

    def detect_and_segment(
        self,
        rgb: np.ndarray,
        target_query: str,
        box_threshold: float = 0.22,
        text_threshold: float = 0.20,
        candidate_filter_fn: Optional[Callable[[float, float, np.ndarray], bool]] = None,
    ) -> Optional[OpenVocabDetection]:
        """Detect all bounding boxes matching `target_query`, filter in 3D if provided, and segment with SAM."""
        H, W = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        prompt = self.normalize_prompt(target_query)

        # 1. GroundingDINO zero-shot box detection
        t0 = time.perf_counter()
        inputs = self.det_processor(images=pil_img, text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.det_model(**inputs)

        # Compatible across transformers 4.x and 5.x signatures
        try:
            results = self.det_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(H, W)],
            )[0]
        except TypeError:
            results = self.det_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(H, W)],
            )[0]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        detect_ms = (time.perf_counter() - t0) * 1000.0

        boxes = results["boxes"].detach().float().cpu().numpy()
        scores = results["scores"].detach().float().cpu().numpy()
        if len(boxes) == 0:
            return None

        # Sort by confidence descending and pick the highest-scoring box passing 3D tabletop workspace filter
        order = np.argsort(-scores)
        chosen_box = None
        chosen_score = 0.0
        for idx in order:
            box = boxes[idx]
            x1, y1, x2, y2 = [float(v) for v in box]
            # Reject overly huge boxes covering > 45% of the frame (e.g., whole table/floor)
            area_frac = max(0.0, (x2 - x1) * (y2 - y1)) / float(W * H)
            if area_frac > 0.45 or area_frac < 0.0005:
                continue
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if candidate_filter_fn is not None and not candidate_filter_fn(cx, cy, box):
                continue
            chosen_box = box
            chosen_score = float(scores[idx])
            break

        if chosen_box is None:
            return None

        # 2. SAM pixel-exact mask segmentation prompted by the chosen bounding box
        t1 = time.perf_counter()
        box_list = [[[float(chosen_box[0]), float(chosen_box[1]), float(chosen_box[2]), float(chosen_box[3])]]]
        sam_inputs = self.sam_processor(pil_img, input_boxes=box_list, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            sam_outputs = self.sam_model(**sam_inputs)
            masks = self.sam_processor.image_processor.post_process_masks(
                sam_outputs.pred_masks.cpu(),
                sam_inputs["original_sizes"].cpu(),
                sam_inputs["reshaped_input_sizes"].cpu(),
            )[0]  # (1, 3, H, W)
            iou_scores = sam_outputs.iou_scores[0, 0].detach().cpu().numpy()
            best_m = int(np.argmax(iou_scores))
            mask_bin = (masks[0, best_m].numpy() > 0).astype(np.uint8)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        seg_ms = (time.perf_counter() - t1) * 1000.0

        ys, xs = np.where(mask_bin > 0)
        if len(xs) >= 10:
            u_c, v_c = float(np.mean(xs)), float(np.mean(ys))
        else:
            u_c = 0.5 * float(chosen_box[0] + chosen_box[2])
            v_c = 0.5 * float(chosen_box[1] + chosen_box[3])

        return OpenVocabDetection(
            prompt=prompt,
            score=chosen_score,
            box_xyxy=chosen_box,
            centroid_uv=(u_c, v_c),
            mask=mask_bin,
            detect_ms=detect_ms,
            seg_ms=seg_ms,
        )
