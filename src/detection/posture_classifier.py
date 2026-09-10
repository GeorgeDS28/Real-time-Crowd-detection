"""
Posture Classifier for CrowdSpaceNet.
Classifies detected people into standing, sitting, and partial/occluded postures.
Computes posture-weighted crowd congestion counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PostureResult:
    box: list[int]          # [x1, y1, x2, y2]
    posture: str            # 'standing', 'sitting', 'partial'
    aspect_ratio: float     # height / width
    weight: float           # contribution weight to crowd risk


POSTURE_WEIGHTS = {
    "standing": 1.0,
    "sitting": 0.4,
    "partial": 0.6,
}


class PostureClassifier:
    """
    Classifies posture based on bounding box geometry, aspect ratio, and boundary truncation.
    """

    def __init__(
        self,
        standing_min_aspect_ratio: float = 1.95,
        sitting_min_aspect_ratio: float = 1.10,
        boundary_margin: int = 6,
    ):
        self.standing_ar = standing_min_aspect_ratio
        self.sitting_ar = sitting_min_aspect_ratio
        self.boundary_margin = boundary_margin

    def classify_box(
        self,
        box: Sequence[float],
        frame_shape: tuple[int, int] | tuple[int, int, int],
    ) -> PostureResult:
        h_frame, w_frame = frame_shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        aspect_ratio = round(h / w, 2)

        # Check if the box touches frame boundaries (truncated / partial person)
        touches_boundary = (
            x1 <= self.boundary_margin
            or y1 <= self.boundary_margin
            or x2 >= (w_frame - self.boundary_margin)
            or y2 >= (h_frame - self.boundary_margin)
        )

        if touches_boundary and (aspect_ratio < self.standing_ar or h < h_frame * 0.15):
            posture = "partial"
        elif aspect_ratio >= self.standing_ar:
            posture = "standing"
        elif aspect_ratio >= self.sitting_ar:
            posture = "sitting"
        else:
            posture = "partial"

        weight = POSTURE_WEIGHTS.get(posture, 1.0)
        return PostureResult(
            box=[x1, y1, x2, y2],
            posture=posture,
            aspect_ratio=aspect_ratio,
            weight=weight,
        )

    def analyze(
        self,
        boxes: Sequence[Sequence[float]] | np.ndarray,
        frame_shape: tuple[int, int] | tuple[int, int, int],
    ) -> dict:
        results: list[PostureResult] = []
        standing_count = 0
        sitting_count = 0
        partial_count = 0

        for box in boxes:
            res = self.classify_box(box, frame_shape)
            results.append(res)
            if res.posture == "standing":
                standing_count += 1
            elif res.posture == "sitting":
                sitting_count += 1
            else:
                partial_count += 1

        raw_count = len(results)
        weighted_count = round(
            standing_count * POSTURE_WEIGHTS["standing"]
            + sitting_count * POSTURE_WEIGHTS["sitting"]
            + partial_count * POSTURE_WEIGHTS["partial"],
            1,
        )

        return {
            "results": results,
            "raw_count": raw_count,
            "standing_count": standing_count,
            "sitting_count": sitting_count,
            "partial_count": partial_count,
            "weighted_count": weighted_count,
            "summary_str": (
                f"Count: {raw_count} (Stand: {standing_count}, "
                f"Sit: {sitting_count}, Part: {partial_count}) | Eff: {weighted_count}"
            ),
        }
