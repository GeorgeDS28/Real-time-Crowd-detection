from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "usable_space_v1.pt"

from src.segmentation.mask_refinement import refine_floor_mask


class UsableSpaceDetector:
    """
    Detects usable floor space from an image using either:
    1. Custom SpaceSegmenterNet V1 (fast, edge-ready, 19+ FPS)
    2. SegFormer (zero-shot ADE20K baseline)
    """

    def __init__(
        self,
        model_type: str = "custom",
        weights_path: Path | str = DEFAULT_WEIGHTS,
        device: str = "cpu",
    ):
        self.model_type = model_type
        self.device = device

        if self.model_type == "custom":
            from src.segmentation.space_segmenter_net import load_model
            self.model = load_model(weights_path=weights_path, device=device)
            self.source_name = "SpaceSegmenterNet-V1 (Custom)"
        elif self.model_type == "segformer":
            from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor
            self.model = UsableSpaceSegmentor()
            self.source_name = "SegFormer-B0"
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Expected 'custom' or 'segformer'.")

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Args:
            frame : BGR OpenCV image

        Returns:
            usable_mask : bool numpy array
        """
        if self.model_type == "custom":
            _, raw_mask = self.model.predict_mask(frame, device=self.device)
        else:
            _, raw_mask = self.model.segment(frame)

        refined_mask = refine_floor_mask(raw_mask)
        usable_mask = refined_mask > 127
        return usable_mask