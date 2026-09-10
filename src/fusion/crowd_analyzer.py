"""
CrowdAnalyzer: Core Fusion and Risk Estimation Module for CrowdSpaceNet.
Combines Usable Space Segmentation, Person Posture Detection, Dynamic USI,
and Optical Flow Motion Analysis to produce comprehensive crowd risk alerts.
"""

from __future__ import annotations

import cv2
import numpy as np


class MotionAnalyzer:
    """
    Lightweight optical flow analyzer for detecting sudden crowd movement,
    directional turbulence, and bottleneck speed surges.
    """

    def __init__(self, pyr_scale: float = 0.5, levels: int = 2, winsize: int = 15):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.prev_gray: np.ndarray | None = None
        self.prev_speed: float = 0.0

    def compute_flow(
        self,
        frame_bgr: np.ndarray,
        usable_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        # Downsample for ultra-fast optical flow computation
        down_w, down_h = min(w, 320), min(h, 240)
        small_gray = cv2.resize(gray, (down_w, down_h), interpolation=cv2.INTER_AREA)

        if self.prev_gray is None or self.prev_gray.shape != small_gray.shape:
            self.prev_gray = small_gray
            return {"mean_speed": 0.0, "max_speed": 0.0, "acceleration": 0.0, "turbulence": 0.0}

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            small_gray,
            None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        self.prev_gray = small_gray

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Filter by usable mask if provided
        if usable_mask is not None:
            mask_small = cv2.resize(
                usable_mask.astype(np.uint8),
                (down_w, down_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            if np.any(mask_small):
                mag = mag[mask_small]
                ang = ang[mask_small]

        mean_speed = float(np.mean(mag)) if mag.size > 0 else 0.0
        max_speed = float(np.percentile(mag, 95)) if mag.size > 0 else 0.0
        acceleration = abs(mean_speed - self.prev_speed)
        self.prev_speed = mean_speed

        # Turbulence / angular dispersion
        if ang.size > 10:
            std_angle = float(np.std(ang))
            turbulence = min(std_angle / (np.pi / 2), 1.0)
        else:
            turbulence = 0.0

        return {
            "mean_speed": round(mean_speed, 2),
            "max_speed": round(max_speed, 2),
            "acceleration": round(acceleration, 2),
            "turbulence": round(turbulence, 2),
        }


class CrowdAnalyzer:
    """
    Fuses space segmentation, posture counts, and motion dynamics to calculate
    the Dynamic Usable Space Index (USI) and early stampede-risk cues.
    """

    def __init__(self):
        self.motion_analyzer = MotionAnalyzer()

    def analyze(
        self,
        usable_mask: np.ndarray,
        people_mask: np.ndarray,
        frame_bgr: np.ndarray | None = None,
        posture_summary: dict | None = None,
    ) -> dict:
        usable_bool = usable_mask.astype(bool)
        people_bool = people_mask.astype(bool)

        occupied_usable_mask = usable_bool & people_bool
        free_usable_mask = usable_bool & ~people_bool
        obstacle_mask = ~usable_bool

        usable_pixels = int(np.sum(usable_bool))
        occupied_usable_pixels = int(np.sum(occupied_usable_mask))
        free_usable_pixels = int(np.sum(free_usable_mask))
        obstacle_pixels = int(np.sum(obstacle_mask))
        total_pixels = int(usable_bool.size)

        # Dynamic Usable Space Index (USI)
        # USI = Free Walkable Space / Total Walkable Space
        if usable_pixels > 0:
            usi = float(free_usable_pixels / usable_pixels)
            occupancy_ratio = float(occupied_usable_pixels / usable_pixels)
        else:
            usi = 1.0 if int(np.sum(people_bool)) == 0 else 0.0
            occupancy_ratio = 1.0 - usi

        usable_ratio = float(usable_pixels / max(total_pixels, 1))
        free_ratio = float(free_usable_pixels / max(total_pixels, 1))

        # Optical flow motion cues
        motion_metrics = (
            self.motion_analyzer.compute_flow(frame_bgr, usable_bool)
            if frame_bgr is not None
            else {"mean_speed": 0.0, "max_speed": 0.0, "acceleration": 0.0, "turbulence": 0.0}
        )

        # Posture-aware effective count
        effective_count = posture_summary.get("weighted_count") if posture_summary else None
        raw_count = posture_summary.get("raw_count") if posture_summary else None

        # Composite Risk Index (CRI) calculation:
        # High occupancy + high speed or sudden surge increases risk
        space_risk = occupancy_ratio  # 0 to 1
        motion_factor = min(motion_metrics["mean_speed"] / 4.0, 1.0)
        surge_factor = min(motion_metrics["acceleration"] / 2.0, 1.0)

        risk_score = round(space_risk * 0.70 + motion_factor * 0.20 + surge_factor * 0.10, 3)

        # Risk level determination
        if usi >= 0.75 and risk_score < 0.30:
            level = "SAFE"
            color = (0, 255, 0)  # Green
            alert_msg = "Safe: Ample usable space available. Normal movement flow."
        elif usi >= 0.50 and risk_score < 0.55:
            level = "MODERATE"
            color = (0, 255, 255)  # Yellow
            alert_msg = "Moderate: Walkable area occupied; movement remains steady."
        elif usi >= 0.28 and risk_score < 0.75:
            level = "HIGH RISK"
            color = (0, 128, 255)  # Orange
            alert_msg = "Warning: Free usable space restricted; high crowd density detected."
        else:
            level = "CRITICAL"
            color = (0, 0, 255)  # Red
            alert_msg = "CRITICAL ALERT: Severe space congestion! Potential stampede hazard!"

        return {
            "occupied_mask": occupied_usable_mask,
            "free_mask": free_usable_mask,
            "obstacle_mask": obstacle_mask,
            "usable_pixels": usable_pixels,
            "occupied_pixels": occupied_usable_pixels,
            "free_pixels": free_usable_pixels,
            "obstacle_pixels": obstacle_pixels,
            "total_pixels": total_pixels,
            "usable_ratio": round(usable_ratio, 3),
            "free_ratio": round(free_ratio, 3),
            "occupied_ratio": round(occupancy_ratio, 3),
            "obstacle_ratio": round(float(obstacle_pixels / max(total_pixels, 1)), 3),
            "usi": round(usi, 3),
            "ors": round(occupancy_ratio, 3),
            "risk_score": risk_score,
            "level": level,
            "color": color,
            "alert_msg": alert_msg,
            "motion": motion_metrics,
            "raw_count": raw_count,
            "effective_count": effective_count,
        }