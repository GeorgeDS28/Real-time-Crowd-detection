from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor
from src.segmentation.mask_refinement import refine_floor_mask


class UsableSpaceDetector:
    """
    Detects usable floor space from an image.

    Pipeline:
        Frame
          ↓
        SegFormer
          ↓
        Raw Floor Mask
          ↓
        Mask Refinement
          ↓
        Boolean Usable Mask
    """

    def __init__(self):
        self.segmentor = UsableSpaceSegmentor()

    def detect(self, frame):
        """
        Args:
            frame : BGR OpenCV image

        Returns:
            usable_mask : bool numpy array
        """

        _, floor_mask = self.segmentor.segment(frame)

        refined_mask = refine_floor_mask(floor_mask)

        usable_mask = refined_mask > 127

        return usable_mask