"""
Training script for Custom Usable-Space Segmenter V1 (SpaceSegmenterNet).
Trains on real ground-truth floor segmentation masks and evaluates IoU, Dice, and Pixel Accuracy.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.dataset import get_dataloaders
from src.segmentation.space_segmenter_net import SpaceSegmenterNet


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def compute_metrics(probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    """Compute IoU, Dice, and Pixel Accuracy for binary mask."""
    preds = (probs >= threshold).float()
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)

    intersection = (preds_flat * targets_flat).sum().item()
    union = (preds_flat + targets_flat).clamp(0, 1).sum().item()
    total_pixels = targets_flat.numel()
    correct_pixels = (preds_flat == targets_flat).sum().item()

    iou = (intersection + 1e-6) / (union + 1e-6)
    dice = (2.0 * intersection + 1e-6) / (preds_flat.sum().item() + targets_flat.sum().item() + 1e-6)
    accuracy = correct_pixels / max(total_pixels, 1)

    return {"iou": iou, "dice": dice, "accuracy": accuracy}


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    num_batches = len(dataloader)

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            metrics = compute_metrics(probs, masks)
            total_iou += metrics["iou"]
            total_dice += metrics["dice"]

    return (
        total_loss / max(num_batches, 1),
        total_iou / max(num_batches, 1),
        total_dice / max(num_batches, 1),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_acc = 0.0
    num_batches = len(dataloader)

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        probs = torch.sigmoid(logits)

        metrics = compute_metrics(probs, masks)
        total_loss += loss.item()
        total_iou += metrics["iou"]
        total_dice += metrics["dice"]
        total_acc += metrics["accuracy"]

    return {
        "loss": total_loss / max(num_batches, 1),
        "iou": total_iou / max(num_batches, 1),
        "dice": total_dice / max(num_batches, 1),
        "accuracy": total_acc / max(num_batches, 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SpaceSegmenterNet on usable-space masks.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--img-size", type=int, default=256, help="Image size (H=W).")
    parser.add_argument("--output-name", type=str, default="usable_space_v1.pt", help="Saved model file name.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu")
    print(f"=== Training SpaceSegmenterNet V1 on {device} ===")
    print(f"Config: Epochs={args.epochs}, BatchSize={args.batch_size}, LR={args.lr}, ImgSize={args.img_size}")

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size),
    )
    print(f"Dataset splits: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")

    model = SpaceSegmenterNet().to(device)
    criterion = CombinedLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = models_dir / args.output_name

    best_val_iou = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        train_loss, train_iou, train_dice = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        ep_dur = time.time() - ep_start

        current_lr = scheduler.get_last_lr()[0]
        val_iou = val_metrics["iou"]
        val_dice = val_metrics["dice"]

        is_best = val_iou > best_val_iou
        if is_best:
            best_val_iou = val_iou
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_iou": val_iou,
                    "val_dice": val_dice,
                    "img_size": args.img_size,
                },
                str(best_weights_path),
            )
            marker = " [* BEST SAVED]"
        else:
            marker = ""

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({ep_dur:.1f}s, lr={current_lr:.6f}) - "
            f"Train Loss: {train_loss:.4f}, IoU: {train_iou:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}, IoU: {val_iou:.4f}, Dice: {val_dice:.4f}{marker}"
        )

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s. Best Val IoU: {best_val_iou:.4f}")
    print(f"Model saved to: {best_weights_path}")

    # Evaluate on held-out test split
    print("\n--- Evaluating Best Model on Held-Out Test Set ---")
    checkpoint = torch.load(str(best_weights_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss:     {test_metrics['loss']:.4f}")
    print(f"Test IoU:      {test_metrics['iou']:.4f} ({test_metrics['iou']*100:.2f}%)")
    print(f"Test Dice:     {test_metrics['dice']:.4f} ({test_metrics['dice']*100:.2f}%)")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")


if __name__ == "__main__":
    main()
