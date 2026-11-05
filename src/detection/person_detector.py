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
        # Otherwise use bounding boxes with ground-plane projection
        # -------------------------------
        if results.boxes is not None:

            for box in results.boxes.xyxy.cpu().numpy():

                x1, y1, x2, y2 = map(int, box)
                bw = max(x2 - x1, 1)
                bh = max(y2 - y1, 1)
                ar = bh / bw

                # If it's a head box (aspect ratio ~1.0-1.5 or compact relative to frame),
                # in CCTV perspective the person stands on the floor beneath their head.
                # Project the standing body column down to the ground plane:
                if ar < 1.6 and bh < height * 0.20:
                    y_ground = min(height, y1 + int(bh * 4.5))
                    x_left = max(0, x1 - int(bw * 0.2))
                    x_right = min(width, x2 + int(bw * 0.2))
                    people_mask[y1:y_ground, x_left:x_right] = True
                else:
                    people_mask[y1:y2, x1:x2] = True

        return people_mask, "boxes"