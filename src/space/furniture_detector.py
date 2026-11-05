"""
Furniture & Seating Space Detector for CrowdSpaceNet Architecture (Space Branch).
Detects chairs, couches, benches, and calculates occupancy status to dynamically
update indoor seating usable space.

Architecture Flow:
Obstacle Space -> Chair/Sofa Detection -> Is Chair Occupied? ->
  - Yes: Skip (Obstacle with human)
  - No: Update Usable Space (Free Seating Capacity +1)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import cv2
import numpy as np
from ultralytics import YOLO

# COCO Furniture Class IDs:
# 56: chair, 57: couch/sofa, 60: dining table
CHAIR_CLASS_IDS = [56, 57]
CLASS_NAMES = {56: "chair", 57: "couch"}


@dataclass
class FurnitureItem:
    box: list[int]             # [x1, y1, x2, y2]
    class_id: int              # 56: chair, 57: couch
    class_name: str            # 'chair' or 'couch'
    confidence: float          # detection confidence
    is_occupied: bool          # True if a person is sitting / overlapping
    overlap_ratio: float       # overlap area / furniture area


@dataclass
class SeatingSummary:
    total_chairs: int
    occupied_chairs: int
    free_chairs: int
    bonus_seating_capacity: int  # +1 capacity for each free chair
    items: list[FurnitureItem]


class FurnitureDetector:
    """
    Detects seating furniture (chairs, couches) and performs spatial occupancy
    reasoning against detected people to update available indoor usable capacity.
    """

    def __init__(
        self,
        model_path: str | Path = "yolo26n.pt",
        confidence: float = 0.20,
        occupancy_threshold: float = 0.20,
        furniture_classes: Sequence[int] = CHAIR_CLASS_IDS,
    ):
        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.occupancy_threshold = occupancy_threshold
        self.furniture_classes = list(furniture_classes)
        self.cached_furniture: list[tuple[list[int], int, float]] | None = None

    def detect_furniture(
        self,
        frame: np.ndarray,
        use_cache: bool = False,
    ) -> list[tuple[list[int], int, float]]:
        """
        Detects furniture in the frame.
        Since furniture is usually stationary in CCTV scenes, caching across
        N frames preserves high FPS.
        Returns:
            list of (box, class_id, confidence)
        """
        if use_cache and self.cached_furniture is not None:
            return self.cached_furniture

        results = self.model(
            frame,
            classes=self.furniture_classes,
            conf=self.confidence,
            verbose=False,
        )[0]

        detected = []
        if results.boxes is not None and len(results.boxes) > 0:
            for b in results.boxes:
                cls_id = int(b.cls.item())
                conf = float(b.conf.item())
                xyxy = [int(v) for v in b.xyxy.cpu().numpy()[0]]
                detected.append((xyxy, cls_id, conf))

        self.cached_furniture = detected
        return detected

    def analyze_occupancy(
        self,
        furniture_list: list[tuple[list[int], int, float]],
        person_boxes: Sequence[Sequence[float]] | np.ndarray,
    ) -> SeatingSummary:
        """
        Classifies each chair as Occupied (Skip) or Free (Update Usable Space)
        based on spatial intersection with detected people.
        """
        items: list[FurnitureItem] = []
        occupied_count = 0
        free_count = 0

        # Convert person boxes to clean list
        p_boxes = []
        if person_boxes is not None and len(person_boxes) > 0:
            for pb in person_boxes:
                p_boxes.append([int(v) for v in pb[:4]])

        for (cx1, cy1, cx2, cy2), cls_id, conf in furniture_list:
            c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
            max_overlap = 0.0

            for px1, py1, px2, py2 in p_boxes:
                # Intersection rectangle
                ix1 = max(cx1, px1)
                iy1 = max(cy1, py1)
                ix2 = min(cx2, px2)
                iy2 = min(cy2, py2)

                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                intersect_area = iw * ih

                overlap = intersect_area / c_area
                if overlap > max_overlap:
                    max_overlap = overlap

            is_occupied = max_overlap >= self.occupancy_threshold
            if is_occupied:
                occupied_count += 1
            else:
                free_count += 1

            cls_name = CLASS_NAMES.get(cls_id, "seating")
            items.append(
                FurnitureItem(
                    box=[cx1, cy1, cx2, cy2],
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(conf, 2),
                    is_occupied=is_occupied,
                    overlap_ratio=round(max_overlap, 3),
                )
            )

        return SeatingSummary(
            total_chairs=len(items),
            occupied_chairs=occupied_count,
            free_chairs=free_count,
            bonus_seating_capacity=free_count,  # each free chair = +1 usable space
            items=items,
        )

    def draw_seating_overlay(
        self,
        frame: np.ndarray,
        seating_summary: SeatingSummary,
    ) -> np.ndarray:
        """
        Renders color-coded furniture bounding boxes:
        - RED: Occupied chair (Occupied seating / human present)
        - CYAN/GREEN: Free chair (Available usable seating capacity +1)
        """
        annotated = frame.copy()

        for item in seating_summary.items:
            x1, y1, x2, y2 = item.box
            if item.is_occupied:
                color = (0, 0, 255)  # Red for occupied
                label = f"{item.class_name} [OCCUPIED]"
            else:
                color = (255, 220, 0)  # Cyan for free usable seating
                label = f"{item.class_name} [FREE: +1 Cap]"

            # Draw rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label banner
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - lh - 6)), (x1 + lw + 6, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        return annotated
