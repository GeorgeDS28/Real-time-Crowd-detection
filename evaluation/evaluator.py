"""
===============================================================================
evaluator.py

Evaluates YOLO predictions using the official COCO evaluation API.

Author : George's IEEE Crowd Detection Project
===============================================================================
"""

from pathlib import Path
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ==============================================================================
# Configuration
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "coco2017labels-segments"
    / "coco"
    / "annotations"
    / "instances_val2017.json"
)

DEFAULT_PRED_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "predictions"
    / "yolo26n_predictions.json"
)


# ==============================================================================
# Evaluation Function
# ==============================================================================

def evaluate(
    prediction_file: Path,
    annotation_file: Path = ANNOTATION_FILE
):
    """
    Evaluate a prediction JSON file against the COCO ground‑truth.

    Parameters
    ----------
    prediction_file : Path
        Path to the prediction JSON file (e.g., yolo26n_predictions.json).
    annotation_file : Path
        Path to the ground‑truth COCO annotation file.

    Returns
    -------
    dict
        Dictionary containing the main metrics.
    """
    prediction_file = Path(prediction_file)
    if not prediction_file.exists():
        raise FileNotFoundError(f"Prediction file not found:\n{prediction_file}")

    annotation_file = Path(annotation_file)
    if not annotation_file.exists():
        raise FileNotFoundError(f"Annotation file not found:\n{annotation_file}")

    # Extract model name from filename (e.g., "yolo26n_predictions" → "yolo26n")
    model_name = prediction_file.stem.replace("_predictions", "")

    print("=" * 70)
    print("COCO Evaluation")
    print(f"Model    : {model_name}")
    print(f"Predictions : {prediction_file}")
    print("=" * 70)

    # Load ground‑truth
    print("\nLoading COCO Ground Truth...")
    coco_gt = COCO(str(annotation_file))

    # Load predictions
    print("Loading Predictions...")
    coco_dt = coco_gt.loadRes(str(prediction_file))

    # Run evaluation
    print("Running COCO Evaluation...")
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")

    # Evaluate only the "person" category (category ID = 1 in COCO)
    evaluator.params.catIds = [1]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats

    metrics = {
        "Model": model_name,
        "AP50_95": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AR100": float(stats[8]),
    }

    return metrics


# ==============================================================================
# Command‑line Argument Parsing
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate COCO prediction JSON."
    )

    parser.add_argument(
        "--pred",
        type=str,
        default=str(DEFAULT_PRED_FILE),
        help="Path to the prediction JSON file."
    )

    return parser.parse_args()


# ==============================================================================
# Main Entry Point
# ==============================================================================

if __name__ == "__main__":
    args = parse_args()
    metrics = evaluate(prediction_file=args.pred)

    print("\n")
    print("=" * 70)
    print("Evaluation Results")
    print("=" * 70)

    for key, value in metrics.items():
        if key == "Model":
            print(f"{key:15s}: {value}")
        else:
            print(f"{key:15s}: {value:.4f}")