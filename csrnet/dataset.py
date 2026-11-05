"""
ShanghaiTech Dataset Loader for CSRNet Training.
"""

import os
import scipy.io
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch


class ShanghaiTechDataset(Dataset):
    """
    ShanghaiTech dataset for CSRNet density estimation.

    Data structure:
    - images/: JPG images
    - ground-truth/: .mat files with point annotations
    """

    def __init__(
        self,
        root_dir,
        split='train',
        part='A',
        transform=None,
        sigma=15.0,  # Gaussian kernel sigma for density map
        subset_size=None,  # Number of images to use (None = all)
    ):
        """
        Args:
            root_dir: Path to ShanghaiTech dataset
            split: 'train' or 'test'
            part: 'A' or 'B'
            transform: Optional transform to be applied on images
            sigma: Standard deviation for Gaussian kernel in density map
            subset_size: Number of images to use (None = all)
        """
        self.root_dir = root_dir
        self.split = split
        self.part = part
        self.transform = transform
        self.sigma = sigma

        # Path to images and ground truth
        self.image_dir = os.path.join(root_dir, f'part_{part}', f'{split}_data', 'images')
        self.gt_dir = os.path.join(root_dir, f'part_{part}', f'{split}_data', 'ground-truth')

        # Get list of image files
        self.image_files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.endswith('.jpg') or f.endswith('.png')
        ])

        # Use subset if specified
        if subset_size is not None and subset_size < len(self.image_files):
            self.image_files = self.image_files[:subset_size]
            print(f"Using subset: {subset_size} images (from {len(self.image_files)} total)")
        else:
            print(f"Loaded {len(self.image_files)} images from {self.image_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        # Load ground truth points
        # ShanghaiTech ground truth files are named like GT_IMG_1.mat
        # Images are named like IMG_1.jpg
        img_id = img_name.replace('.jpg', '').replace('.png', '')
        gt_name = f'GT_{img_id}.mat'
        gt_path = os.path.join(self.gt_dir, gt_name)

        # Load .mat file
        mat = scipy.io.loadmat(gt_path)
        # Extract point annotations
        points = mat['image_info'][0][0][0][0][0]  # (N, 2) array of (x, y) coordinates

        # Apply transform to image
        if self.transform:
            image = self.transform(image)

        # CSRNet downsamples by 8x, so generate density map at downsampled resolution
        img_height, img_width = image.shape[1:]
        downsampled_size = (img_height // 8, img_width // 8)

        # Scale points to downsampled resolution
        points_scaled = points / 8.0

        # Generate density map at downsampled resolution
        density_map = self.generate_density_map(points_scaled, downsampled_size, self.sigma / 8.0)

        # Convert to tensor
        density_map = torch.from_numpy(density_map).unsqueeze(0).float()

        return image, density_map, len(points)

    def generate_density_map(self, points, img_size, sigma):
        """
        Generate density map using Gaussian kernels (optimized).

        Args:
            points: (N, 2) array of (x, y) coordinates
            img_size: (height, width) of image
            sigma: Standard deviation for Gaussian kernel

        Returns:
            density_map: (height, width) array
        """
        from scipy.ndimage import gaussian_filter

        height, width = img_size
        density_map = np.zeros((height, width), dtype=np.float32)

        if len(points) == 0:
            return density_map

        # Create sparse density map by placing 1s at point locations
        for point in points:
            x, y = point.astype(int)

            # Ensure point is within image bounds
            if 0 <= x < width and 0 <= y < height:
                density_map[y, x] = 1

        # Apply Gaussian filter to smooth the sparse map
        density_map = gaussian_filter(density_map, sigma=sigma)

        return density_map


if __name__ == "__main__":
    # Test dataset loader
    from torchvision import transforms
    import sys
    from pathlib import Path

    # Add project root to path
    project_root = Path(__file__).resolve().parent.parent
    sys.path.append(str(project_root))

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = ShanghaiTechDataset(
        root_dir=str(project_root / 'datasets' / 'ShanghaiTech'),
        split='train',
        part='A',
        transform=transform,
        sigma=15.0
    )

    print(f"Dataset size: {len(dataset)}")

    # Load first sample
    image, density_map, num_points = dataset[0]

    print(f"Image shape: {image.shape}")
    print(f"Density map shape: {density_map.shape}")
    print(f"Number of people: {num_points}")
    print(f"Density map sum: {density_map.sum().item():.2f}")
