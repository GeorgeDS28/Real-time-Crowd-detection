"""
SpaceSegmenterNet: Ultra-lightweight Usable-Space Segmentation Model.
Designed for real-time edge/CCTV deployment on CPU.
Features multi-scale inverted residual blocks and U-Net style skip connections.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, stride: int = 1, groups: int = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """MobileNet-style inverted bottleneck residual block."""

    def __init__(self, in_c: int, out_c: int, stride: int, expand_ratio: int = 2):
        super().__init__()
        self.stride = stride
        self.use_residual = self.stride == 1 and in_c == out_c
        hidden_dim = int(round(in_c * expand_ratio))

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_c, hidden_dim, kernel_size=1))

        # Depthwise 3x3
        layers.append(ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, stride=stride, groups=hidden_dim))
        # Pointwise 1x1 linear
        layers.extend([
            nn.Conv2d(hidden_dim, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class DecoderBlock(nn.Module):
    """Decoder block with bilinear upsampling, skip concatenation, and convolution."""

    def __init__(self, in_c: int, skip_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNReLU(in_c + skip_c, out_c, kernel_size=3),
            ConvBNReLU(out_c, out_c, kernel_size=3),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            # Ensure matching dimensions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SpaceSegmenterNet(nn.Module):
    """
    CrowdSpaceNet Usable Space Segmentation Network V1.
    Encoder: Inverted residual depthwise-separable pyramid.
    Decoder: Skip-connected feature fusion upsampler.
    Output: 1-channel binary logits for usable floor vs obstacle.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 1, base_channels: int = 16):
        super().__init__()

        # Stem: [B, in_c, H, W] -> [B, base, H/2, W/2]
        self.stem = ConvBNReLU(in_channels, base_channels, kernel_size=3, stride=2)

        # Stage 1: [B, base, H/2, W/2] -> skip1
        self.stage1 = nn.Sequential(
            InvertedResidual(base_channels, base_channels, stride=1, expand_ratio=1),
            InvertedResidual(base_channels, base_channels * 2, stride=1, expand_ratio=2),
        )

        # Stage 2: [B, base*2, H/4, W/4] -> skip2
        self.stage2 = nn.Sequential(
            InvertedResidual(base_channels * 2, base_channels * 2, stride=2, expand_ratio=2),
            InvertedResidual(base_channels * 2, base_channels * 4, stride=1, expand_ratio=2),
        )

        # Stage 3: [B, base*4, H/8, W/8] -> skip3
        self.stage3 = nn.Sequential(
            InvertedResidual(base_channels * 4, base_channels * 4, stride=2, expand_ratio=2),
            InvertedResidual(base_channels * 4, base_channels * 6, stride=1, expand_ratio=2),
        )

        # Stage 4: [B, base*6, H/16, W/16] (bottleneck)
        self.bottleneck = nn.Sequential(
            InvertedResidual(base_channels * 6, base_channels * 8, stride=2, expand_ratio=2),
            InvertedResidual(base_channels * 8, base_channels * 8, stride=1, expand_ratio=2),
        )

        # Decoder with skip connections
        # Up from H/16 to H/8: neck (128) + skip3 (96) -> out (64)
        self.dec3 = DecoderBlock(in_c=base_channels * 8, skip_c=base_channels * 6, out_c=base_channels * 4)

        # Up from H/8 to H/4: d3 (64) + skip2 (64) -> out (32)
        self.dec2 = DecoderBlock(in_c=base_channels * 4, skip_c=base_channels * 4, out_c=base_channels * 2)

        # Up from H/4 to H/2: d2 (32) + skip1 (32) -> out (16)
        self.dec1 = DecoderBlock(in_c=base_channels * 2, skip_c=base_channels * 2, out_c=base_channels)

        # Final upsampling from H/2 to full H, W
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(base_channels, base_channels, kernel_size=3),
            nn.Conv2d(base_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x_stem = self.stem(x)          # H/2
        skip1 = self.stage1(x_stem)    # H/2
        skip2 = self.stage2(skip1)     # H/4
        skip3 = self.stage3(skip2)     # H/8
        neck = self.bottleneck(skip3)  # H/16

        # Decoder
        d3 = self.dec3(neck, skip3)    # H/8
        d2 = self.dec2(d3, skip2)      # H/4
        d1 = self.dec1(d2, skip1)      # H/2

        out = self.final_up(d1)        # H, W
        return out

    def predict_mask(
        self,
        frame_bgr: np.ndarray,
        img_size: tuple[int, int] = (256, 256),
        threshold: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Inference helper for OpenCV BGR frame.
        Returns:
            prob_map: float32 ndarray [H, W] in [0.0, 1.0]
            binary_mask: uint8 ndarray [H, W] with {0, 255}
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        target_w, target_h = img_size
        resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Normalize
        norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).float().to(device)

        self.eval()
        with torch.no_grad():
            logits = self.forward(tensor)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        # Resize back to original frame dimensions
        prob_orig = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary_orig = (prob_orig >= threshold).astype(np.uint8) * 255

        return prob_orig, binary_orig


def load_model(weights_path: Path | str | None = None, device: str = "cpu") -> SpaceSegmenterNet:
    """Instantiate SpaceSegmenterNet and optionally load checkpoint weights."""
    model = SpaceSegmenterNet().to(device)
    if weights_path is not None:
        path = Path(weights_path)
        if path.exists():
            checkpoint = torch.load(str(path), map_location=device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model.load_state_dict(checkpoint)
            model.eval()
    return model
