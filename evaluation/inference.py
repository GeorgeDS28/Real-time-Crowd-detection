"""
================================================================================
inference.py

Runs YOLO inference on the COCO validation dataset and saves predictions in the
official COCO Detection JSON format.

Author : George's IEEE Crowd Detection Project
================================================================================
"""

from pathlib import Path
import json
import time
import argparse
import torch
from tqdm import tqdm
from ultralytics import YOLO

# ==============================================================================
# Configuration
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Model directory (place your .pt files here)
MODEL_DIR = PROJECT_ROOT / "models"

# COCO validation images
IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "coco2017labels-segments"
    / "coco"
    / "images"
    / "val2017"
)

# Output directory for prediction JSONs
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "predictions"

# Inference parameters
CONFIDENCE_THRESHOLD = 0.25
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # auto-select

# COCO person class mapping
YOLO_PERSON_CLASS = 0
COCO_PERSON_CATEGORY = 1

# Valid image extensions
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ==============================================================================
# Utility Functions
# ==============================================================================

def coco_image_id(image_path: Path) -> int:
    """Extract COCO image ID from filename (e.g., 000000123456.jpg -> 123456)."""
    return int(image_path.stem)

def xyxy_to_xywh(box):
    """Convert [x1, y1, x2, y2] -> [x, y, width, height]."""
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]

# ==============================================================================
# Main Inference Function
# ==============================================================================

def run_inference(
    model_path: str,
    image_dir: Path = IMAGE_DIR,
    output_json: Path = None,
    conf_threshold: float = CONFIDENCE_THRESHOLD,
    batch_size: int = BATCH_SIZE,
    device: str = DEVICE
):
    """
    Runs inference on every validation image.

    Parameters
    ----------
    model_path : str or Path
        Path to YOLO model file (e.g., "yolo26n.pt").
    image_dir : Path
        Directory containing COCO val2017 images.
    output_json : Path or None
        Where to save predictions. If None, auto-generate based on model name.
    conf_threshold : float
        Confidence threshold for detections.
    batch_size : int
        Batch size for inference.
    device : str
        Device to run inference on ('cpu', 'cuda', etc.).
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found:\n{image_dir}")

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found:\n{model_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if output_json is None:
        output_json = OUTPUT_DIR / f"{model_path.stem}_predictions.json"
    else:
        output_json = Path(output_json)

    print("=" * 70)
    print(f"Loading Model : {model_path}")
    print(f"Device        : {device}")
    print("=" * 70)

    model = YOLO(str(model_path))

    # Gather all image files
    image_files = sorted(
        f for f in image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    )

    if not image_files:
        raise RuntimeError("No valid image files found in the directory.")

    print(f"Found {len(image_files)} images. Processing in batches of {batch_size}.")

    predictions = []
    skipped = 0          # images with zero person detections
    start_time = time.time()

    # --------------------------------------------------------------------------
    # Manual batch processing (memory‑efficient and scalable)
    # --------------------------------------------------------------------------
    for i in tqdm(range(0, len(image_files), batch_size),
                  desc="Running Inference",
                  unit="batch"):
        batch = image_files[i:i + batch_size]
        batch_paths = [str(p) for p in batch]

        # Run inference on this batch
        results = model.predict(
            source=batch_paths,
            conf=conf_threshold,
            batch=len(batch),          # actual batch size (last may be smaller)
            device=device,
            verbose=False
        )

        # Process each image in the batch
        for image_path, result in zip(batch, results):
            image_id = coco_image_id(image_path)

            # If no boxes at all, count as skipped
            if result.boxes is None:
                skipped += 1
                continue

            person_found = False
            for box in result.boxes:
                cls = int(box.cls.item())
                if cls != YOLO_PERSON_CLASS:
                    continue

                person_found = True
                confidence = float(box.conf.item())
                bbox = box.xyxy[0].tolist()

                predictions.append({
                    "image_id": image_id,
                    "category_id": COCO_PERSON_CATEGORY,
                    "bbox": xyxy_to_xywh(bbox),
                    "score": confidence
                })

            if not person_found:
                skipped += 1

    total_time = time.time() - start_time

    # Save predictions (compact JSON, no pretty‑print)
    with open(output_json, "w") as f:
        json.dump(predictions, f)

    print("\n")
    print(f"Model              : {model_path.stem}")
    print("=" * 70)
    print("Inference Completed")
    print("=" * 70)
    print(f"Images Processed   : {len(image_files)}")
    print(f"Images Skipped     : {skipped} (no person detections)")
    print(f"Person Predictions : {len(predictions)}")
    print(f"Time Taken         : {total_time:.2f} sec")
    print(f"Output JSON        : {output_json}")
    print("=" * 70)

    return predictions


# ==============================================================================
# Command‑line Argument Parsing
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO inference on the COCO validation dataset."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=str(MODEL_DIR / "yolo26n.pt"),
        help="Path to the YOLO model (.pt file)."
    )

    return parser.parse_args()


# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    args = parse_args()
    run_inference(model_path=args.model)