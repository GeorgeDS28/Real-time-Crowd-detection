import numpy as np


class CrowdAnalyzer:

    def __init__(self):
        pass

    def analyze(self, usable_mask, people_mask):

        occupied_usable_mask = usable_mask & people_mask
        free_usable_mask = usable_mask & ~people_mask
        obstacle_mask = ~usable_mask

        usable_pixels = np.sum(usable_mask)
        occupied_usable_pixels = np.sum(occupied_usable_mask)
        free_usable_pixels = np.sum(free_usable_mask)
        obstacle_pixels = np.sum(obstacle_mask)

        total_pixels = usable_mask.size

        usable_ratio = usable_pixels / total_pixels
        occupied_usable_ratio = occupied_usable_pixels / max(usable_pixels, 1)
        free_usable_ratio = free_usable_pixels / total_pixels
        obstacle_ratio = obstacle_pixels / total_pixels

        return {
            "occupied_mask": occupied_usable_mask,
            "free_mask": free_usable_mask,
            "obstacle_mask": obstacle_mask,
            "usable_pixels": usable_pixels,
            "occupied_pixels": occupied_usable_pixels,
            "free_pixels": free_usable_pixels,
            "obstacle_pixels": obstacle_pixels,
            "total_pixels": total_pixels,
            "usable_ratio": usable_ratio,
            "occupied_ratio": occupied_usable_ratio,
            "free_ratio": free_usable_ratio,
            "obstacle_ratio": obstacle_ratio,
        }