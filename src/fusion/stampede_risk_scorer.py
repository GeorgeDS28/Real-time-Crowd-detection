"""
StampedeRiskScorer: Computer-vision-based early-warning score for conditions
associated with stampede risk.

This module implements a normalized risk score (0-100) based on five components:
- Density risk (people per square metre)
- Capacity risk (people vs safe capacity)
- Growth-rate risk (rapid crowd accumulation)
- Available-space risk (limited walkable floor)
- Uncertainty penalty (detector vs density disagreement)

As per academic literature, this is an early-warning indicator, not a guaranteed
prediction. Stampedes depend on human behavior, panic, communication, barriers,
and venue management beyond what computer vision can detect.

References:
- NDMA (India) Guidance on Managing Crowds: https://ndma.gov.in/sites/default/files/PDF/Reports/managingcrowdsguide.pdf
- Nature: Automated stampede detection using crowd density and spatio-temporal features
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Deque
from collections import deque
import numpy as np


@dataclass
class RiskComponents:
    """Individual risk components for stampede risk assessment."""
    density_risk: float  # D_t: 0.0 to 1.0
    capacity_risk: float  # C_t: 0.0 to 1.0
    growth_risk: float  # G_t: 0.0 to 1.0
    available_space_risk: float  # A_t: 0.0 to 1.0
    uncertainty_penalty: float  # U_t: 0.0 to 1.0


@dataclass
class StampedeRiskResult:
    """Complete stampede risk assessment result."""
    score: float  # 0 to 100
    level: str  # "Safe", "Moderate", "High", "Critical"
    color: tuple[int, int, int]  # BGR color for visualization
    components: RiskComponents
    recommendation: str


class StampedeRiskScorer:
    """
    Computes a normalized stampede risk score based on density, capacity,
    growth rate, available space, and count uncertainty.

    The score follows the formula:
    S_t = 100 * (w_D*D_t + w_C*C_t + w_G*G_t + w_A*A_t + w_U*U_t)

    Default weights (can be tuned per venue):
    - w_D = 0.35 (density)
    - w_C = 0.25 (capacity)
    - w_G = 0.20 (growth rate)
    - w_A = 0.15 (available space)
    - w_U = 0.05 (uncertainty)
    """

    # Risk level thresholds (configurable per venue policy)
    LEVEL_THRESHOLDS = {
        "Safe": (0, 24),
        "Moderate": (25, 49),
        "High": (50, 74),
        "Critical": (75, 100),
    }

    # Level colors (BGR format for OpenCV)
    LEVEL_COLORS = {
        "Safe": (0, 255, 0),  # Green
        "Moderate": (0, 255, 255),  # Yellow
        "High": (0, 128, 255),  # Orange
        "Critical": (0, 0, 255),  # Red
    }

    def __init__(
        self,
        weight_density: float = 0.35,
        weight_capacity: float = 0.25,
        weight_growth: float = 0.20,
        weight_available_space: float = 0.15,
        weight_uncertainty: float = 0.05,
        safe_density: float = 1.0,  # persons per sqm
        critical_density: float = 4.0,  # persons per sqm
        safe_capacity: int | None = None,  # If None, estimated from area
        critical_growth_rate: int = 20,  # people per minute
        growth_window_frames: int = 30,  # frames to track growth (~1 sec at 30fps)
        fps: float = 30.0,
    ):
        """
        Initialize the stampede risk scorer.

        Args:
            weight_density: Weight for density risk component
            weight_capacity: Weight for capacity risk component
            weight_growth: Weight for growth rate risk component
            weight_available_space: Weight for available space risk component
            weight_uncertainty: Weight for uncertainty penalty
            safe_density: Safe crowd density (persons/sqm)
            critical_density: Critical crowd density (persons/sqm)
            safe_capacity: Safe capacity for the monitored area (people)
            critical_growth_rate: Critical growth rate (people/minute)
            growth_window_frames: Number of frames to track for growth rate
            fps: Video frame rate for growth rate calculation
        """
        # Validate weights sum to 1.0
        total_weight = (
            weight_density + weight_capacity + weight_growth +
            weight_available_space + weight_uncertainty
        )
        if not np.isclose(total_weight, 1.0, atol=0.01):
            raise ValueError(
                f"Risk weights must sum to 1.0, got {total_weight:.3f}. "
                f"Adjust weights to sum to 1.0."
            )

        self.weights = {
            "density": weight_density,
            "capacity": weight_capacity,
            "growth": weight_growth,
            "available_space": weight_available_space,
            "uncertainty": weight_uncertainty,
        }

        self.safe_density = safe_density
        self.critical_density = critical_density
        self.safe_capacity = safe_capacity
        self.critical_growth_rate = critical_growth_rate
        self.growth_window_frames = growth_window_frames
        self.fps = fps

        # Temporal tracking for growth rate
        self.count_history: Deque[int] = deque(maxlen=growth_window_frames)
        self.frame_count = 0

    def compute_density_risk(
        self,
        people_count: int,
        monitored_area_sqm: float,
    ) -> float:
        """
        Compute density risk based on people per square metre.

        D_t = clip((rho_t - rho_safe) / (rho_critical - rho_safe), 0, 1)

        where rho_t = N_t / A_monitor
        """
        if monitored_area_sqm <= 0:
            return 0.0

        density = people_count / monitored_area_sqm

        if self.critical_density <= self.safe_density:
            return 0.0

        risk = (density - self.safe_density) / (self.critical_density - self.safe_density)
        return float(np.clip(risk, 0.0, 1.0))

    def compute_capacity_risk(
        self,
        people_count: int,
        monitored_area_sqm: float,
    ) -> float:
        """
        Compute capacity risk based on people vs safe capacity.

        C_t = clip(N_t / C_safe, 0, 1)

        If safe_capacity is not set, estimate it as:
        C_safe = A_monitor * safe_density
        """
        if self.safe_capacity is not None:
            capacity = self.safe_capacity
        else:
            # Estimate safe capacity from area
            capacity = int(monitored_area_sqm * self.safe_density)

        if capacity <= 0:
            return 0.0

        risk = people_count / capacity
        return float(np.clip(risk, 0.0, 1.0))

    def compute_growth_risk(
        self,
        current_count: int,
    ) -> float:
        """
        Compute growth-rate risk based on rapid crowd accumulation.

        G_t = clip(max(0, N_t - N_{t-k}) / G_critical, 0, 1)

        where k is the growth window in frames.
        """
        self.count_history.append(current_count)
        self.frame_count += 1

        if len(self.count_history) < 2:
            return 0.0

        # Get count from k frames ago
        k = self.growth_window_frames
        if len(self.count_history) >= k:
            past_count = self.count_history[0]
        else:
            past_count = self.count_history[0]

        growth = max(0, current_count - past_count)

        # Convert frame-based growth to per-minute rate
        growth_per_minute = growth * (self.fps / k)

        if self.critical_growth_rate <= 0:
            return 0.0

        risk = growth_per_minute / self.critical_growth_rate
        return float(np.clip(risk, 0.0, 1.0))

    def compute_available_space_risk(
        self,
        usable_area_sqm: float,
        walkable_area_sqm: float,
    ) -> float:
        """
        Compute available-space risk based on limited walkable floor.

        A_t = 1 - (A_usable / A_walkable)

        High value when usable floor space becomes limited.
        """
        if walkable_area_sqm <= 0:
            return 0.0

        usable_ratio = usable_area_sqm / walkable_area_sqm
        risk = 1.0 - usable_ratio
        return float(np.clip(risk, 0.0, 1.0))

    def compute_uncertainty_penalty(
        self,
        detector_count: int,
        density_estimate: int,
        reference_count: int | None = None,
    ) -> float:
        """
        Compute uncertainty penalty when detector and density estimates disagree.

        U_t = clip(|N_det - N_density| / N_reference, 0, 1)

        If reference_count is None, use detector_count as reference.
        """
        reference = reference_count if reference_count is not None else detector_count

        if reference <= 0:
            return 0.0

        disagreement = abs(detector_count - density_estimate)
        risk = disagreement / reference
        return float(np.clip(risk, 0.0, 1.0))

    def determine_risk_level(self, score: float) -> tuple[str, tuple[int, int, int]]:
        """
        Determine risk level and color based on score.

        Returns:
            (level_name, bgr_color)
        """
        for level, (min_score, max_score) in self.LEVEL_THRESHOLDS.items():
            if min_score <= score <= max_score:
                return level, self.LEVEL_COLORS[level]

        # Fallback for edge cases
        if score < 0:
            return "Safe", self.LEVEL_COLORS["Safe"]
        return "Critical", self.LEVEL_COLORS["Critical"]

    def get_recommendation(self, level: str) -> str:
        """Get recommendation based on risk level."""
        recommendations = {
            "Safe": "Normal crowd conditions. Continue monitoring.",
            "Moderate": "Moderate crowd density. Monitor entry/exit flow.",
            "High": "High crowd density. Consider restricting further entry.",
            "Critical": "CRITICAL: Severe congestion! Initiate crowd control measures immediately.",
        }
        return recommendations.get(level, "Monitor the situation.")

    def compute_score(
        self,
        people_count: int,
        monitored_area_sqm: float,
        usable_area_sqm: float,
        walkable_area_sqm: float,
        density_estimate: int | None = None,
    ) -> StampedeRiskResult:
        """
        Compute the complete stampede risk score.

        Args:
            people_count: Detected number of people (N_t)
            monitored_area_sqm: Total monitored area in square metres
            usable_area_sqm: Free usable floor area in square metres
            walkable_area_sqm: Total walkable floor area in square metres
            density_estimate: Alternative count from density estimation (optional)

        Returns:
            StampedeRiskResult with score, level, components, and recommendation
        """
        # Compute individual risk components
        density_risk = self.compute_density_risk(people_count, monitored_area_sqm)
        capacity_risk = self.compute_capacity_risk(people_count, monitored_area_sqm)
        growth_risk = self.compute_growth_risk(people_count)
        available_space_risk = self.compute_available_space_risk(
            usable_area_sqm, walkable_area_sqm
        )

        # Uncertainty penalty (if density estimate provided)
        if density_estimate is not None:
            uncertainty_penalty = self.compute_uncertainty_penalty(
                people_count, density_estimate
            )
        else:
            uncertainty_penalty = 0.0

        components = RiskComponents(
            density_risk=density_risk,
            capacity_risk=capacity_risk,
            growth_risk=growth_risk,
            available_space_risk=available_space_risk,
            uncertainty_penalty=uncertainty_penalty,
        )

        # Compute weighted score
        score = 100.0 * (
            self.weights["density"] * density_risk +
            self.weights["capacity"] * capacity_risk +
            self.weights["growth"] * growth_risk +
            self.weights["available_space"] * available_space_risk +
            self.weights["uncertainty"] * uncertainty_penalty
        )

        score = float(np.clip(score, 0.0, 100.0))

        # Determine level and color
        level, color = self.determine_risk_level(score)
        recommendation = self.get_recommendation(level)

        return StampedeRiskResult(
            score=round(score, 1),
            level=level,
            color=color,
            components=components,
            recommendation=recommendation,
        )

    def reset_history(self):
        """Reset temporal tracking history (e.g., when video restarts)."""
        self.count_history.clear()
        self.frame_count = 0
