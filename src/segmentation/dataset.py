"""
Space Segmentation Dataset and DataLoader module for CrowdSpaceNet.
Loads images and ground-truth/pseudo binary usable space masks.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "dataset_manifest.csv"

# ImageNet normalization statistics
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SpaceSegmentationDataset(Dataset):
    """
    PyTorch Dataset for usable-space segmentation.
    Reads image and mask paths from the unified dataset manifest.
    """

    def __init__(
        self,
        manifest_path: Path | str = DEFAULT_MANIFEST,
        split: str = "train",
        scene_type: str | None = None,
        img_size: tuple[int, int] = (256, 256),
        augment: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.scene_type = scene_type
        self.img_size = img_size
        self.augment = augment and (split == "train")
        self.samples: list[dict[str, str]] = []

        self._load_samples()

    def _load_samples(self) -> None:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found at {self.manifest_path}")

        with self.manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                # Must have an existing mask
                mask_rel = row.get("space_mask_path", "").strip()
                if not mask_rel:
                    continue

                # Filter by split if specified
                if self.split != "all" and row.get("split", "").strip() != self.split:
                    continue

                # Filter by scene if specified
                if self.scene_type and row.get("scene_type", "").strip() != self.scene_type:
                    continue

                img_path = PROJECT_ROOT / row["image_path"]
                mask_path = PROJECT_ROOT / mask_rel

                if img_path.exists() and mask_path.exists():
                    self.samples.append(
                        {
                            "image_path": str(img_path),
                            "mask_path": str(mask_path),
                            "scene_type": row.get("scene_type", ""),
                            "mask_source": row.get("mask_source", ""),
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        image_bgr = cv2.imread(sample["image_path"])
        if image_bgr is None:
            raise RuntimeError(f"Failed to read image at {sample['image_path']}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        mask_raw = cv2.imread(sample["mask_path"], cv2.IMREAD_UNCHANGED)
        if mask_raw is None:
            raise RuntimeError(f"Failed to read mask at {sample['mask_path']}")

        # Handle RGBA or single channel
        if mask_raw.ndim == 3:
            mask_binary = (mask_raw[:, :, 0] > 127).astype(np.float32)
        else:
            mask_binary = (mask_raw > 127).astype(np.float32)

        # Resize
        target_w, target_h = self.img_size
        image_resized = cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask_binary, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        # Data augmentation for training
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image_resized = np.fliplr(image_resized).copy()
                mask_resized = np.fliplr(mask_resized).copy()

            # Random brightness adjustment
            if random.random() > 0.5:
                factor = random.uniform(0.8, 1.2)
                image_resized = np.clip(image_resized * factor, 0, 255).astype(np.uint8)

        # Normalize image to [0, 1] then ImageNet standard
        img_float = image_resized.astype(np.float32) / 255.0
        img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD

        # Convert to tensors [C, H, W]
        img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0).float()

        return img_tensor, mask_tensor


def get_dataloaders(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    batch_size: int = 8,
    img_size: tuple[int, int] = (256, 256),
    scene_type: str | None = None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train, val, and test DataLoaders for space segmentation.
    """
    train_ds = SpaceSegmentationDataset(
        manifest_path=manifest_path,
        split="train",
        scene_type=scene_type,
        img_size=img_size,
        augment=True,
    )
    val_ds = SpaceSegmentationDataset(
        manifest_path=manifest_path,
        split="val",
        scene_type=scene_type,
        img_size=img_size,
        augment=False,
    )
    test_ds = SpaceSegmentationDataset(
        manifest_path=manifest_path,
        split="test",
        scene_type=scene_type,
        img_size=img_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=len(train_ds) > batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader
