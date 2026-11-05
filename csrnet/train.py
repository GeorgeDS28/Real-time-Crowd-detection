"""
CSRNet Training Script for ShanghaiTech Dataset.
"""

import os
import sys
from pathlib import Path
import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.cuda.amp import GradScaler, autocast

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from csrnet.model import CSRNet
from csrnet.dataset import ShanghaiTechDataset


def train_epoch(model, dataloader, criterion, optimizer, device, scaler):
    """
    Train for one epoch.
    """
    model.train()
    total_loss = 0.0
    count = 0

    for batch_idx, (images, density_maps, gt_counts) in enumerate(dataloader):
        images = images.to(device)
        density_maps = density_maps.to(device)

        optimizer.zero_grad()

        # Mixed precision training
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, density_maps)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        count += 1

        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / count


def validate(model, dataloader, criterion, device):
    """
    Validate the model.
    """
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_mse = 0.0
    count = 0

    with torch.no_grad():
        for images, density_maps, gt_counts in dataloader:
            images = images.to(device)
            density_maps = density_maps.to(device)

            outputs = model(images)
            loss = criterion(outputs, density_maps)

            # Calculate MAE and MSE for count estimation
            pred_counts = outputs.sum(dim=(1, 2, 3)).cpu().numpy()
            gt_counts_np = gt_counts.numpy()

            mae = abs(pred_counts - gt_counts_np).mean()
            mse = ((pred_counts - gt_counts_np) ** 2).mean()

            total_loss += loss.item()
            total_mae += mae
            total_mse += mse
            count += 1

    return total_loss / count, total_mae / count, (total_mse / count) ** 0.5


def main():
    parser = argparse.ArgumentParser(description="Train CSRNet on ShanghaiTech")
    parser.add_argument("--root", type=str, default="datasets/ShanghaiTech", help="Dataset root directory")
    parser.add_argument("--part", type=str, default="A", choices=["A", "B"], help="Dataset part")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-7, help="Learning rate")
    parser.add_argument("--sigma", type=float, default=15.0, help="Gaussian kernel sigma")
    parser.add_argument("--workers", type=int, default=4, help="Number of data loading workers")
    parser.add_argument("--checkpoint-dir", type=str, default="csrnet/checkpoints", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--train-subset", type=int, default=None, help="Number of training images to use (None = all)")
    parser.add_argument("--test-subset", type=int, default=None, help="Number of test images to use (None = all)")

    args = parser.parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load datasets
    print("Loading datasets...")
    train_dataset = ShanghaiTechDataset(
        root_dir=args.root,
        split='train',
        part=args.part,
        transform=transform,
        sigma=args.sigma,
        subset_size=args.train_subset
    )

    test_dataset = ShanghaiTechDataset(
        root_dir=args.root,
        split='test',
        part=args.part,
        transform=transform,
        sigma=args.sigma,
        subset_size=args.test_subset
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True if device.type == 'cuda' else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True if device.type == 'cuda' else False
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Load model
    print("Loading CSRNet model...")
    model = CSRNet(load_vgg_weights=True)
    model = model.to(device)

    # Loss function (MSE for density map regression)
    criterion = nn.MSELoss()

    # Optimizer (SGD with momentum as in original CSRNet paper)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.95,
        weight_decay=5e-4
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # Mixed precision training
    scaler = GradScaler()

    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

    # Training loop
    best_mae = float('inf')

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 50)

        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        print(f"Train Loss: {train_loss:.4f}")

        # Validate
        val_loss, mae, rmse = validate(model, test_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}")

        # Update learning rate
        scheduler.step()
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.2e}")

        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'mae': mae,
            'rmse': rmse,
        }

        # Save latest checkpoint
        torch.save(checkpoint, os.path.join(args.checkpoint_dir, 'latest.pth'))

        # Save best checkpoint
        if mae < best_mae:
            best_mae = mae
            torch.save(checkpoint, os.path.join(args.checkpoint_dir, 'best.pth'))
            print(f"New best model saved with MAE: {mae:.2f}")

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, os.path.join(args.checkpoint_dir, f'epoch_{epoch + 1}.pth'))

    print("\nTraining completed!")
    print(f"Best MAE: {best_mae:.2f}")


if __name__ == "__main__":
    main()
