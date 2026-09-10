"""
Benchmark and Evaluation script for Usable-Space Segmentation Models.
Compares SegFormer Baseline against Custom SpaceSegmenterNet V1 on Corridor Test Set.
Metrics: IoU, Dice Score, Pixel Accuracy, Inference Latency (ms), and FPS.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.dataset import get_dataloaders
from src.segmentation.space_segmenter_net import SpaceSegmenterNet, load_model
# SegFormer is imported lazily inside benchmark_segformer to avoid slow startup


def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, float, float]:
    p = pred_bin.flatten().astype(bool)
    g = gt_bin.flatten().astype(bool)

    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    total = len(p)
    correct = (p == g).sum()

    iou = float((intersection + 1e-6) / (union + 1e-6))
    dice = float((2.0 * intersection + 1e-6) / (p.sum() + g.sum() + 1e-6))
    acc = float(correct / max(total, 1))

    return iou, dice, acc


def benchmark_custom_model(test_loader, weights_path: Path):
    print("\nEvaluating Custom SpaceSegmenterNet V1...")
    model = SpaceSegmenterNet()
    if weights_path.exists():
        checkpoint = torch.load(str(weights_path), map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ious, dices, accs, times = [], [], [], []

    # Warmup
    dummy = torch.randn(1, 3, 256, 256)
    for _ in range(5):
        _ = model(dummy)

    for images, masks in test_loader:
        for i in range(images.shape[0]):
            img = images[i : i + 1]
            gt = masks[i, 0].numpy() > 0.5

            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(img)
                prob = torch.sigmoid(logits)[0, 0].numpy()
            pred = prob >= 0.5
            t1 = time.perf_counter()

            times.append((t1 - t0) * 1000.0)
            iou, dice, acc = compute_metrics(pred, gt)
            ious.append(iou)
            dices.append(dice)
            accs.append(acc)

    params = sum(p.numel() for p in model.parameters())
    return {
        "model": "CrowdSpaceNet SpaceSegmenterNet V1 (Custom)",
        "parameters": params,
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "latency_ms": round(float(np.mean(times)), 2),
        "fps": round(1000.0 / float(np.mean(times)), 2),
    }


def benchmark_segformer(test_ds_samples: list[dict]):
    print("\nEvaluating Baseline SegFormer (ADE20K B0)...")
    print("Loading SegFormer (note: Hugging Face transformers import may take ~15-20s on Windows)...")
    try:
        from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor
        segmentor = UsableSpaceSegmentor()
    except Exception as exc:
        print(f"Could not load SegFormer: {exc}")
        return None

    ious, dices, accs, times = [], [], [], []

    for sample in test_ds_samples:
        img_bgr = cv2.imread(sample["image_path"])
        mask_raw = cv2.imread(sample["mask_path"], cv2.IMREAD_UNCHANGED)
        if img_bgr is None or mask_raw is None:
            continue

        gt = (mask_raw[:, :, 0] > 127) if mask_raw.ndim == 3 else (mask_raw > 127)

        t0 = time.perf_counter()
        _, floor_mask = segmentor.segment(img_bgr)
        t1 = time.perf_counter()

        pred = floor_mask > 127
        times.append((t1 - t0) * 1000.0)
        iou, dice, acc = compute_metrics(pred, gt)
        ious.append(iou)
        dices.append(dice)
        accs.append(acc)

    params = sum(p.numel() for p in segmentor.model.parameters())
    return {
        "model": "SegFormer-B0 Baseline (ADE20K Zero-Shot)",
        "parameters": params,
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "latency_ms": round(float(np.mean(times)), 2),
        "fps": round(1000.0 / float(np.mean(times)), 2),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate usable-space segmentation models.")
    parser.add_argument("--skip-segformer", action="store_true", help="Only evaluate Custom SpaceSegmenterNet V1.")
    args = parser.parse_args()

    print("==========================================================")
    print("  CrowdSpaceNet Usable-Space Segmentation Benchmark Suite ")
    print("==========================================================")

    _, _, test_loader = get_dataloaders(batch_size=1, img_size=(256, 256))
    test_samples = test_loader.dataset.samples
    print(f"Corridor Ground-Truth Test Set: {len(test_samples)} frames")

    weights_path = PROJECT_ROOT / "models" / "usable_space_v1.pt"
    custom_results = benchmark_custom_model(test_loader, weights_path)

    results = [custom_results]
    if not args.skip_segformer:
        segformer_results = benchmark_segformer(test_samples)
        if segformer_results:
            results.insert(0, segformer_results)

    # Print Table
    print("\n" + "=" * 80)
    print(f"{'Model Name':<42} | {'IoU':<7} | {'Dice':<7} | {'Acc':<7} | {'Latency':<8} | {'FPS':<6}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['model']:<42} | {r['mean_iou']*100:>5.2f}% | {r['mean_dice']*100:>5.2f}% | "
            f"{r['mean_accuracy']*100:>5.2f}% | {r['latency_ms']:>6.1f}ms | {r['fps']:>6.1f}"
        )
    print("=" * 80)

    # Save to JSON
    out_json = PROJECT_ROOT / "evaluation" / "results" / "space_segmentation_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed benchmark results saved to: {out_json}")


if __name__ == "__main__":
    main()
