#test_segmentation.py

from pathlib import Path
import sys
import cv2
from torch import unique

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor


IMAGE_PATH = "data/samples/crowd3_reference.png"

frame = cv2.imread(IMAGE_PATH)

segmentor = UsableSpaceSegmentor()

prediction, floor_mask = segmentor.segment(frame)


print(prediction.shape)
print(prediction.dtype)

print("Unique classes:", sorted(set(prediction.flatten())))

unique = sorted(set(prediction.flatten()))


labels = segmentor.model.config.id2label

print("\nDetected Classes:\n")

for cls in unique:
       print(f"{cls:3} -> {labels[cls]}")

print(frame.shape)
print(floor_mask.shape)       

cv2.imshow("Original", frame)
cv2.imshow("Floor Mask", floor_mask)

cv2.waitKey(0)
cv2.destroyAllWindows()       