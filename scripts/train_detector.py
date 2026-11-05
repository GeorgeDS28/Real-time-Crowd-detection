"""
Train / Fine-Tune Custom Crowd Detector V1 using YOLO26 on Indoor CCTV Crowds.
Saves best weights to models/crowd_detector_v1.pt and records metrics.
"""

import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "configs" / "indoor1_crowd.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "yolo26n.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Custom Crowd Detector V1")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to dataset yaml config")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Base YOLO weights")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--name", type=str, default="crowd_detector_v1", help="Run experiment name")
    return parser.parse_args()


def main():
    args = parse_args()
    print("==================================================")
    print("    CrowdSpaceNet: Custom Detector V1 Training    ")
    print("==================================================")
    print(f"Dataset Config: {args.data}")
    print(f"Base Backbone:  {args.model}")
    print(f"Epochs:         {args.epochs}")
    print(f"Batch Size:     {args.batch}")
    print(f"Image Size:     {args.imgsz}")

    if not Path(args.data).exists():
        raise FileNotFoundError(f"Config not found at {args.data}. Run preparation script first!")

    model = YOLO(args.model)

    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device="cpu",
        name=args.name,
        plots=True,
        save=True,
        verbose=True,
    )

    # Copy best weights to models/
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    dest_pt = OUTPUT_DIR / f"{args.name}.pt"

    if best_pt.exists():
        shutil.copy(best_pt, dest_pt)
        print("\n==================================================")
        print(f" Training Complete! Best model saved to:\n {dest_pt}")
        print("==================================================")
    else:
        print(f"Training completed. Check results in: {results.save_dir}")


if __name__ == "__main__":
    main()
