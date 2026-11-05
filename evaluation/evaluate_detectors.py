"""
Comparative Benchmark Script for Crowd Person Detectors on Held-Out Mall Test Set.
Evaluates:
- Generic YOLO26 Baseline (yolo26n.pt)
- Custom Detector V1 (models/crowd_detector_v1.pt, trained on Indoor1)
Metrics:
- Detection: Precision, Recall, mAP@50, mAP@50-95
- Crowd Counting: MAE (Mean Absolute Error), RMSE (Root Mean Square Error)
- Runtime: Latency (ms per image) and FPS on CPU
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MALL_TEST_IMAGES = PROJECT_ROOT / "data" / "raw" / "Mall" / "test" / "images"
MALL_TEST_LABELS = PROJECT_ROOT / "data" / "raw" / "Mall" / "test" / "labels"
DATA_YAML = PROJECT_ROOT / "configs" / "mall_crowd.yaml"
OUTPUT_JSON = PROJECT_ROOT / "evaluation" / "results" / "detector_benchmark.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_ground_truth(label_file: Path) -> int:
    if not label_file.exists():
        return 0
    with label_file.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def evaluate_model_on_test_set(
    model_path: Path | str,
    model_name: str,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
    imgsz: int = 640,
    max_images: int | None = None,
) -> dict:
    print(f"\n=======================================================")
    print(f" Evaluating: {model_name}")
    print(f" Weights:    {model_path}")
    print(f"=======================================================")

    model = YOLO(str(model_path))

    # 1. Ultralytics official val metrics on test split if config exists
    mAP50 = 0.0
    mAP50_95 = 0.0
    precision = 0.0
    recall = 0.0

    if DATA_YAML.exists():
        try:
            print("Running Ultralytics validation on test split...")
            val_results = model.val(
                data=str(DATA_YAML),
                split="test",
                batch=8,
                imgsz=imgsz,
                conf=conf_thresh,
                iou=iou_thresh,
                device="cpu",
                verbose=False,
            )
            precision = float(val_results.results_dict.get("metrics/precision(B)", 0.0))
            recall = float(val_results.results_dict.get("metrics/recall(B)", 0.0))
            mAP50 = float(val_results.results_dict.get("metrics/mAP50(B)", 0.0))
            mAP50_95 = float(val_results.results_dict.get("metrics/mAP50-95(B)", 0.0))
        except Exception as exc:
            print(f"Note: Standard validation step skipped ({exc}), evaluating counting directly.")

    # 2. Per-image counting MAE, RMSE, and Latency
    image_files = sorted(
        [p for p in MALL_TEST_IMAGES.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    )
    if max_images is not None and max_images > 0:
        image_files = image_files[:max_images]

    print(f"Evaluating crowd counting accuracy across {len(image_files)} test images...")

    abs_errors = []
    sq_errors = []
    latencies = []
    gt_counts = []
    pred_counts = []

    # Warmup
    if image_files:
        _ = model(image_files[0], verbose=False, conf=conf_thresh, imgsz=imgsz, device="cpu")

    for img_path in image_files:
        lbl_path = MALL_TEST_LABELS / f"{img_path.stem}.txt"
        gt_c = count_ground_truth(lbl_path)

        t0 = time.perf_counter()
        results = model(
            img_path,
            classes=[0],
            conf=conf_thresh,
            iou=iou_thresh,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )[0]
        t1 = time.perf_counter()

        pred_c = len(results.boxes) if results.boxes is not None else 0
        latencies.append((t1 - t0) * 1000.0)

        err = pred_c - gt_c
        abs_errors.append(abs(err))
        sq_errors.append(err ** 2)
        gt_counts.append(gt_c)
        pred_counts.append(pred_c)

    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    rmse = float(math.sqrt(np.mean(sq_errors))) if sq_errors else 0.0
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    fps = round(1000.0 / mean_lat, 1) if mean_lat > 0 else 0.0

    return {
        "model_name": model_name,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50": round(mAP50, 4),
        "mAP50_95": round(mAP50_95, 4),
        "counting_mae": round(mae, 2),
        "counting_rmse": round(rmse, 2),
        "latency_ms": round(mean_lat, 1),
        "fps": fps,
        "test_images_count": len(image_files),
        "mean_gt_count": round(float(np.mean(gt_counts)), 1) if gt_counts else 0.0,
        "mean_pred_count": round(float(np.mean(pred_counts)), 1) if pred_counts else 0.0,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate detectors on Mall test set")
    parser.add_argument("--baseline", type=str, default="yolo26n.pt", help="Baseline weights")
    parser.add_argument("--custom", type=str, default="models/crowd_detector_v1.pt", help="Custom detector weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image resolution")
    parser.add_argument("--max-images", type=int, default=100, help="Number of test images to evaluate (e.g. 100 for fast, -1 for all)")
    return parser.parse_args()


def main():
    args = parse_args()
    max_imgs = None if args.max_images < 0 else args.max_images

    print("==========================================================================")
    print("      CrowdSpaceNet: Held-Out Mall Test Set Comparative Benchmark        ")
    print("==========================================================================")
    print(f"Test Images Directory: {MALL_TEST_IMAGES}")
    print(f"Sample Limit:          {'All' if max_imgs is None else max_imgs} images")
    print(f"Confidence Threshold:  {args.conf}")

    custom_path = PROJECT_ROOT / args.custom
    baseline_path = PROJECT_ROOT / args.baseline

    results = []

    # 1. Evaluate Generic Baseline
    if baseline_path.exists():
        base_res = evaluate_model_on_test_set(
            model_path=baseline_path,
            model_name="Generic YOLO26 Baseline (COCO)",
            conf_thresh=args.conf,
            imgsz=args.imgsz,
            max_images=max_imgs,
        )
        results.append(base_res)
    else:
        print(f"Warning: Baseline model {baseline_path} not found.")

    # 2. Evaluate Custom Detector V1
    if custom_path.exists():
        cust_res = evaluate_model_on_test_set(
            model_path=custom_path,
            model_name="CrowdSpaceNet Custom Detector V1",
            conf_thresh=args.conf,
            imgsz=args.imgsz,
            max_images=max_imgs,
        )
        results.append(cust_res)
    else:
        print(f"Warning: Custom model {custom_path} not found.")

    # Print Table
    print("\n" + "=" * 90)
    print(f"{'Model Name':<34} | {'mAP@50':<8} | {'Precision':<10} | {'Recall':<8} | {'Counting MAE':<13} | {'FPS':<6}")
    print("-" * 90)
    for r in results:
        map_str = f"{r['mAP50']*100:.1f}%" if r['mAP50'] > 0 else "N/A"
        prec_str = f"{r['precision']*100:.1f}%" if r['precision'] > 0 else "N/A"
        rec_str = f"{r['recall']*100:.1f}%" if r['recall'] > 0 else "N/A"
        print(
            f"{r['model_name']:<34} | {map_str:<8} | {prec_str:<10} | {rec_str:<8} | "
            f"{r['counting_mae']:<13.2f} | {r['fps']:>5.1f}"
        )
    print("=" * 90)

    # Save to JSON
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark results successfully saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
