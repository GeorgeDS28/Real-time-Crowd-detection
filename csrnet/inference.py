"""
CSRNet Inference Script for People Counting.
Can be integrated with the main video processing pipeline.
"""

import os
import sys
from pathlib import Path
import argparse

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from csrnet.model import CSRNet


class CSRNetEstimator:
    """
    CSRNet-based people count estimator.
    """

    def __init__(self, checkpoint_path, device='cuda'):
        """
        Initialize CSRNet estimator.

        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Load model
        self.model = CSRNet(load_vgg_weights=False)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        # Data transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        print(f"CSRNet loaded from {checkpoint_path}")
        print(f"Device: {self.device}")

    def estimate(self, image):
        """
        Estimate people count from an image.

        Args:
            image: PIL Image or numpy array

        Returns:
            count: Estimated number of people
            density_map: Density map (optional)
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            raise TypeError("Input must be PIL Image or numpy array")

        # Preprocess
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            density_map = self.model(input_tensor)

        # Calculate count
        count = density_map.sum().item()

        return count, density_map.cpu()


def main():
    parser = argparse.ArgumentParser(description="CSRNet inference for people counting")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    args = parser.parse_args()

    # Initialize estimator
    estimator = CSRNetEstimator(args.checkpoint, args.device)

    if args.image:
        # Single image inference
        image = Image.open(args.image).convert('RGB')
        count, density_map = estimator.estimate(image)

        print(f"Image: {args.image}")
        print(f"Estimated count: {count:.1f}")
        print(f"Density map shape: {density_map.shape}")
    else:
        print("No image provided. Use --image to run inference on a single image.")


if __name__ == "__main__":
    main()
