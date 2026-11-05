"""
Test CSRNet model on ShanghaiTech Part B test set.
Evaluates MAE, MSE, and count accuracy.
"""

import sys
from pathlib import Path
import scipy.io
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from csrnet.model import CSRNet


def load_shanghai_test_data(part='B'):
    """
    Load ShanghaiTech test data.

    Args:
        part: 'A' or 'B'

    Returns:
        List of (image_path, ground_truth_count) tuples
    """
    data_path = PROJECT_ROOT / "datasets" / "ShanghaiTech" / f"part_{part}" / "test_data"
    image_dir = data_path / "images"
    gt_dir = data_path / "ground-truth"

    test_data = []

    for img_file in sorted(image_dir.glob("*.jpg")):
        img_id = img_file.stem
        gt_file = gt_dir / f"GT_{img_id}.mat"

        if gt_file.exists():
            # Load ground truth count
            mat = scipy.io.loadmat(str(gt_file))
            points = mat['image_info'][0][0][0][0][0]
            gt_count = len(points)

            test_data.append((str(img_file), gt_count))

    return test_data


def evaluate_csrnet(checkpoint_path, part='B', device='cpu'):
    """
    Evaluate CSRNet on ShanghaiTech test set.

    Args:
        checkpoint_path: Path to trained model checkpoint
        part: 'A' or 'B'
        device: 'cpu' or 'cuda'
    """
    print(f"Loading CSRNet from {checkpoint_path}...")
    print(f"Device: {device}")
    print(f"Testing on ShanghaiTech Part {part}")
    print("=" * 60)

    # Load model
    model = CSRNet(load_vgg_weights=False)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Data transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load test data
    test_data = load_shanghai_test_data(part)
    print(f"Loaded {len(test_data)} test images")

    # Evaluate
    mae_list = []
    mse_list = []
    predictions = []

    print("\nEvaluating...")
    for i, (img_path, gt_count) in enumerate(test_data):
        # Load image
        image = Image.open(img_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            density_map = model(input_tensor)

        # Calculate count
        pred_count = density_map.sum().item()

        # Calculate errors
        abs_error = abs(pred_count - gt_count)
        squared_error = (pred_count - gt_count) ** 2

        mae_list.append(abs_error)
        mse_list.append(squared_error)
        predictions.append((img_path, gt_count, pred_count))

        if (i + 1) % 20 == 0:
            print(f"Processed {i + 1}/{len(test_data)} images")

    # Calculate metrics
    mae = np.mean(mae_list)
    mse = np.mean(mse_list)
    rmse = np.sqrt(mse)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Test images: {len(test_data)}")
    print("=" * 60)

    # Show some examples
    print("\nSample predictions:")
    for i in range(min(5, len(predictions))):
        img_path, gt_count, pred_count = predictions[i]
        error = abs(pred_count - gt_count)
        print(f"  {Path(img_path).name}: GT={gt_count}, Pred={pred_count:.1f}, Error={error:.1f}")

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'predictions': predictions
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate CSRNet on ShanghaiTech")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to CSRNet checkpoint")
    parser.add_argument("--part", type=str, default="B", choices=["A", "B"], help="ShanghaiTech part")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use")

    args = parser.parse_args()

    evaluate_csrnet(args.checkpoint, args.part, args.device)
