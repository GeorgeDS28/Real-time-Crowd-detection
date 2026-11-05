"""
Density Estimator: Alternative people count estimation using density maps.

This module provides a density-based count estimation to validate detector
counts and compute count confidence. It uses a simplified CSRNet-like approach
with Gaussian density maps for robust counting in dense crowds.

Note: For production use, this should be replaced with a trained CSRNet model.
This implementation provides a baseline using detected boxes as density priors.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


class DensityEstimator:
    """
    Estimates people count using density map generation.

    This creates Gaussian density maps from detected bounding boxes and
    integrates them to produce an alternative count estimate. This helps
    validate detector counts and compute count confidence.
    """

    def __init__(
        self,
        sigma: float = 15.0,  # Gaussian kernel size for density maps
        min_sigma: float = 5.0,
        max_sigma: float = 25.0,
    ):
        """
        Initialize the density estimator.

        Args:
            sigma: Standard deviation for Gaussian kernels
            min_sigma: Minimum sigma for small boxes
            max_sigma: Maximum sigma for large boxes
        """
        self.sigma = sigma
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma

    def estimate_from_boxes(
        self,
        boxes: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> int:
        """
        Estimate count from bounding boxes using density map integration.

        Args:
            boxes: Array of bounding boxes [x1, y1, x2, y2]
            frame_shape: (height, width) of the frame

        Returns:
            Estimated people count from density map
        """
        if len(boxes) == 0:
            return 0

        height, width = frame_shape[:2]
        density_map = np.zeros((height, width), dtype=np.float32)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            bw = max(x2 - x1, 1)
            bh = max(y2 - y1, 1)

            # Adaptive sigma based on box size
            box_diagonal = np.sqrt(bw**2 + bh**2)
            sigma = np.clip(box_diagonal / 4.0, self.min_sigma, self.max_sigma)

            # Create Gaussian at box center
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # Generate 2D Gaussian
            y_grid, x_grid = np.ogrid[:height, :width]
            gaussian = np.exp(
                -((x_grid - cx)**2 + (y_grid - cy)**2) / (2 * sigma**2)
            )
            gaussian = gaussian / (2 * np.pi * sigma**2)

            # Add to density map
            density_map += gaussian

        # Normalize and integrate
        density_map = gaussian_filter(density_map, sigma=self.sigma)

        # Estimate count by integrating density map
        # Each person contributes approximately 1.0 to the integral
        estimated_count = int(np.round(np.sum(density_map)))

        return max(0, estimated_count)

    def estimate_from_mask(
        self,
        people_mask: np.ndarray,
        sigma: float | None = None,
    ) -> int:
        """
        Estimate count from binary mask using density map integration.

        Args:
            people_mask: Binary mask of detected people
            sigma: Optional override for Gaussian kernel size

        Returns:
            Estimated people count from density map
        """
        if sigma is None:
            sigma = self.sigma

        height, width = people_mask.shape[:2]

        # Convert mask to float
        mask_float = people_mask.astype(np.float32)

        # Apply Gaussian smoothing to create density map
        density_map = gaussian_filter(mask_float, sigma=sigma)

        # Estimate count by integrating density map
        # This is a rough estimate; tune based on your use case
        estimated_count = int(np.round(np.sum(density_map) / (np.pi * sigma**2)))

        return max(0, estimated_count)

    def compute_count_confidence(
        self,
        detector_count: int,
        density_count: int,
    ) -> float:
        """
        Compute confidence in the detector count based on agreement with density estimate.

        Args:
            detector_count: Count from object detector
            density_count: Count from density estimation

        Returns:
            Confidence score between 0.0 and 1.0
        """
        if detector_count == 0 and density_count == 0:
            return 1.0

        reference = max(detector_count, density_count)
        if reference == 0:
            return 1.0

        disagreement = abs(detector_count - density_count)
        confidence = max(0.0, 1.0 - (disagreement / reference))

        return float(confidence)
