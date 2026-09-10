from pathlib import Path
import shutil
import random

random.seed(42)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COCO_IMAGES = (
    PROJECT_ROOT
    / "datasets"
    / "coco2017labels-segments"
    / "coco"
    / "images"
    / "val2017"
)

OUTPUT = PROJECT_ROOT / "evaluation" / "images"
OUTPUT.mkdir(parents=True, exist_ok=True)

images = list(COCO_IMAGES.glob("*.jpg"))

print(f"Found {len(images)} images")

sample_size = min(200, len(images))
selected = random.sample(images, sample_size)

for img in selected:
    shutil.copy(img, OUTPUT / img.name)

print(f"Copied {len(selected)} images.")