"""
Evaluate YOLO person counting on ShanghaiTech Part B
using the provided ground-truth .mat files.
"""

from pathlib import Path
import sys
import math
import csv

import cv2
from scipy.io import loadmat
from tqdm import tqdm

# =====================================================
# Project Root
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# =====================================================
# Import YOLO detector
# =====================================================

from src.detection.person_detector import PersonDetector

# =====================================================
# Configuration
# =====================================================

IMAGE_DIR = PROJECT_ROOT / "evaluation" / "images" / "shanghai_images"
GT_DIR = PROJECT_ROOT / "evaluation" / "ground-truth"

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "csv"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "shanghai_count_evaluation.csv"

MODEL = "yolo26n.pt"

# =====================================================
# Load YOLO
# =====================================================

print("Loading YOLO...")

detector = PersonDetector(
    model_path=MODEL,
    confidence=0.20,
    iou=0.50,
    imgsz=960,
)

images = sorted(IMAGE_DIR.glob("*.jpg"))

print(f"\nFound {len(images)} images.\n")

# =====================================================
# Statistics
# =====================================================

mae = 0.0
mse = 0.0
accuracy_sum = 0.0

header = [
    "image",
    "ground_truth",
    "predicted",
    "error",
    "absolute_error",
    "accuracy_percent",
]

# =====================================================
# Evaluation
# =====================================================

with open(OUTPUT_CSV, "w", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(header)

    for image_path in tqdm(images):

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        # -------------------------
        # YOLO Prediction
        # -------------------------

        results = detector.detect(image)

        predicted_count = len(results.boxes)

        # -------------------------
        # Read Ground Truth
        # -------------------------

        mat_name = "GT_" + image_path.stem + ".mat"

        mat_path = GT_DIR / mat_name

        if not mat_path.exists():
            print(f"Missing: {mat_name}")
            continue

        mat = loadmat(mat_path)



        number = mat["image_info"][0][0]["number"]

        gt_count = int(number[0][0][0][0])



        # -------------------------
        # Errors
        # -------------------------

        error = predicted_count - gt_count

        abs_error = abs(error)

        mae += abs_error

        mse += error ** 2

        if gt_count > 0:
            accuracy = max(
                0,
                100 * (1 - abs_error / gt_count),
            )
        else:
            accuracy = 100

        accuracy_sum += accuracy

        writer.writerow([
            image_path.name,
            gt_count,
            predicted_count,
            error,
            abs_error,
            round(accuracy, 2),
        ])

# =====================================================
# Final Metrics
# =====================================================

N = len(images)

mae /= N

rmse = math.sqrt(mse / N)

mean_accuracy = accuracy_sum / N

print("\n==============================")
print("ShanghaiTech Count Evaluation")
print("==============================")

print(f"Images              : {N}")
print(f"MAE                 : {mae:.2f}")
print(f"RMSE                : {rmse:.2f}")
print(f"Count Accuracy (%)  : {mean_accuracy:.2f}")

print(f"\nCSV saved to:\n{OUTPUT_CSV}")