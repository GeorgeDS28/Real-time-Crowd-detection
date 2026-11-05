"""
CrowdAnalyzer: People Counting Module with YOLO26.
YOLO-only approach for mall CCTV crowd counting.
"""

from __future__ import annotations

import numpy as np


class CrowdAnalyzer:
    """
    Crowd analyzer that uses YOLO for people counting.
    """

    def __init__(self):
        """
        Initialize the crowd analyzer.
        """
        pass

    def analyze(
        self,
        yolo_count: int,
    ) -> dict:
        """
        Analyze and return the people count.

        Args:
            yolo_count: Count from YOLO detector

        Returns:
            Dictionary with people count and method used
        """
        return {
            "people_count": int(yolo_count),
            "method": "YOLO26",
            "yolo_count": yolo_count,
        }
