"""
Generate predicted usable-space masks for the evaluation dataset.
"""

from pathlib import Path
import sys
import cv2
from tqdm import tqdm

# ------------------------------------------------------------
# Add project root
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# ------------------------------------------------------------
# Import your existing SegFormer class
# ------------------------------------------------------------
from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
IMAGE_DIR = PROJECT_ROOT / "evaluation" /  "images" /"shanghai_images"

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "masks_pred"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------
segmentor = UsableSpaceSegmentor()

# ------------------------------------------------------------
# Process images
# ------------------------------------------------------------
images = sorted(IMAGE_DIR.glob("*.jpg"))

print(f"Found {len(images)} images.")

for image_path in tqdm(images):

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read {image_path.name}")
        continue

    _, floor_mask = segmentor.segment(image)

    output_path = OUTPUT_DIR / f"{image_path.stem}.png"

    cv2.imwrite(str(output_path), floor_mask)

print("\nDone!")
print(f"Masks saved to:\n{OUTPUT_DIR}")