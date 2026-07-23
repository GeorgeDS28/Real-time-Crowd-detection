from ultralytics import YOLO
import cv2
import numpy as np


class PersonDetector:
    def __init__(
        self,
        model_path,
        confidence=0.20,
        iou=0.50,
        imgsz=960,
    ):
        """
        Initialize the YOLO person detector.
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz

    def detect(self, frame):
        """
        Run person detection on a frame.

        Returns:
            results : Ultralytics Results object
        """
        results = self.model(
            frame,
            classes=[0],           # Person class only
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )[0]

        return results

    def build_people_mask(self, results, frame_shape):
        """
        Build a binary mask representing all detected people.

        Uses segmentation masks if available.
        Falls back to bounding boxes otherwise.

        Returns:
            people_mask (bool ndarray)
            source ("segments" or "boxes")
        """

        height, width = frame_shape[:2]
        people_mask = np.zeros((height, width), dtype=bool)

        # -------------------------------
        # Use segmentation masks if available
        # -------------------------------
        if results.masks is not None:

            for mask in results.masks.data.cpu().numpy():

                resized = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

                people_mask |= resized.astype(bool)

            return people_mask, "segments"

        # -------------------------------
        # Otherwise use bounding boxes
        # -------------------------------
        if results.boxes is not None:

            for box in results.boxes.xyxy.cpu().numpy():

                x1, y1, x2, y2 = map(int, box)

                people_mask[y1:y2, x1:x2] = True

        return people_mask, "boxes"