#usable_space_segmentor.py

from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation,
)

import torch
import cv2


FLOOR_CLASS_ID = 3


class UsableSpaceSegmentor:

    def __init__(self):

        model_name = "nvidia/segformer-b0-finetuned-ade-512-512"

        print("Loading SegFormer...")

        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name)

        print("SegFormer loaded successfully!")

    def segment(self, frame):
    
        original_height, original_width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        inputs = self.processor(images=rgb, return_tensors="pt")

        with torch.no_grad():
          outputs = self.model(**inputs)

        logits = outputs.logits

        predicted = logits.argmax(dim=1)

        prediction = predicted.squeeze().cpu().numpy()

        floor_mask = (prediction == FLOOR_CLASS_ID).astype("uint8") * 255

        floor_mask = cv2.resize(
        floor_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST
        )

        return prediction, floor_mask