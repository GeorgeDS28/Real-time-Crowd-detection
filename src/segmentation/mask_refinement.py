# src/segmentation/mask_refinement.py

import cv2
import numpy as np


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected white region in a binary mask.

    Args:
        mask: Binary mask (0 or 255)

    Returns:
        Binary mask containing only the largest connected component.
    """

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    # No foreground pixels
    if num_labels <= 1:
        return mask

    # Ignore background (label 0)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    refined = np.zeros_like(mask)
    refined[labels == largest_label] = 255

    return refined


def refine_floor_mask(
    mask: np.ndarray,
    closing_kernel_size: int = 9,
    opening_kernel_size: int = 5,
    keep_largest: bool = True,
) -> np.ndarray:
    """
    Refine a binary floor mask using morphological operations.

    Pipeline:
        Closing -> Opening -> Largest Connected Component

    Args:
        mask: Binary mask (0 or 255)
        closing_kernel_size: Kernel size for closing
        opening_kernel_size: Kernel size for opening
        keep_largest: Whether to keep only the largest connected region

    Returns:
        Refined binary mask
    """

    # Ensure binary
    mask = (mask > 0).astype(np.uint8) * 255

    closing_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (closing_kernel_size, closing_kernel_size),
    )

    opening_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (opening_kernel_size, opening_kernel_size),
    )

    # Fill holes
    refined = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        closing_kernel,
    )

    # Remove tiny noise
    refined = cv2.morphologyEx(
        refined,
        cv2.MORPH_OPEN,
        opening_kernel,
    )

    # Keep only the floor region
    if keep_largest:
        refined = keep_largest_component(refined)

    return refined