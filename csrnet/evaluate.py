"""
CSRNet Evaluation Script.
"""

import os
import sys
from pathlib import Path
import argparse

import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from csrnet.model import CSRNet
from csrnet.dataset import ShanghaiTechDataset


def evaluate(model, dataloader, device):
    """
    Evaluate the model.
    """
    model.eval()
    pred_counts = []
    gt_counts = []

    with torch.no_grad():
        for images, density_maps, gt_count in dataloader:
            images = images.to(device)

            outputs = model(images)

            # Calculate predicted count
            pred_count = outputs.sum(dim=(1, 2, 3)).cpu().numpy()
            pred_counts.extend(pred_count)
            gt_counts.extend(gt_count.numpy())

    pred_counts = np.array(pred_counts)
    gt_counts = np.array(gt_counts)

    # Calculate metrics
    mae = np.abs(pred_counts - gt_counts).mean()
    mse = ((pred_counts - gt_counts) ** 2).mean()
    rmse = np.sqrt(mse)

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'pred_counts': pred_counts,
        'gt_counts': gt_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate CSRNet on ShanghaiTech")
    parser.add_argument("--root", type=str, default="datasets/ShanghaiTech", help="Dataset root directory")
    parser.add_argument("--part", type=str, default="A", choices=["A", "B"], help="Dataset part")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"], help="Dataset split")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--sigma", type=float, default=15.0, help="Gaussian kernel sigma")
    parser.add_argument("--workers", type=int, default=4, help="Number of data loading workers")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--subset", type=int, default=None, help="Number of images to use (None = all)")

    args = parser.parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load dataset
    print(f"Loading {args.split} dataset...")
    dataset = ShanghaiTechDataset(
        root_dir=args.root,
        split=args.split,
        part=args.part,
        transform=transform,
        sigma=args.sigma,
        subset_size=args.subset
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True if device.type == 'cuda' else False
    )

    print(f"Samples: {len(dataset)}")

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = CSRNet(load_vgg_weights=False)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    # Evaluate
    print("Evaluating...")
    results = evaluate(model, dataloader, device)

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"MAE:  {results['mae']:.2f}")
    print(f"MSE:  {results['mse']:.2f}")
    print(f"RMSE: {results['rmse']:.2f}")
    print("=" * 50)

    # Print some sample predictions
    print("\nSample Predictions:")
    print("GT Count | Pred Count | Error")
    print("-" * 40)
    for i in range(min(10, len(results['gt_counts']))):
        gt = results['gt_counts'][i]
        pred = results['pred_counts'][i]
        error = abs(pred - gt)
        print(f"{gt:9.0f} | {pred:10.1f} | {error:5.1f}")


if __name__ == "__main__":
    main()
