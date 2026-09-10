"""
Runs the complete YOLOv11 + SegFormer crowd analysis pipeline
on the evaluation dataset and saves the results to CSV.
"""

from pathlib import Path
import sys
import time
import csv
import cv2
from tqdm import tqdm

# ==========================================================
# Project Root
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# ==========================================================
# Import your classes
# ==========================================================
from src.detection.person_detector import PersonDetector
from src.segmentation.usable_space_detector import UsableSpaceDetector
from src.fusion.crowd_analyzer import CrowdAnalyzer

# ==========================================================
# Configuration
# ==========================================================

IMAGE_DIR = PROJECT_ROOT / "evaluation" / "images" /"shanghai_images"

CSV_DIR = PROJECT_ROOT / "evaluation" / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = CSV_DIR / "system_results.csv"

MODEL = "yolo26n.pt"

CONF = 0.20
IOU = 0.50
IMGSZ = 960

# ==========================================================
# Load models
# ==========================================================

print("Loading YOLO...")
detector = PersonDetector(
    model_path=MODEL,
    confidence=CONF,
    iou=IOU,
    imgsz=IMGSZ,
)

print("Loading SegFormer...")
segmentor = UsableSpaceDetector()

print("Loading Crowd Analyzer...")
analyzer = CrowdAnalyzer()

images = sorted(IMAGE_DIR.glob("*.jpg"))

print(f"\nFound {len(images)} evaluation images.\n")

# ==========================================================
# CSV Header
# ==========================================================

header = [
    "image",
    "person_count",
    "usable_pixels",
    "occupied_pixels",
    "free_pixels",
    "obstacle_pixels",
    "USI",
    "ORS",
    "occupied_ratio",
    "crowd_level",
    "valid_segmentation",
    "inference_time_ms",
    "fps",
]

# ==========================================================
# Crowd Level Function
# ==========================================================

def crowd_level(ors):

    if ors < 0.20:
        return "Safe"

    elif ors < 0.40:
        return "Moderate"

    elif ors < 0.60:
        return "Crowded"

    return "Critical"

# ==========================================================
# Run Evaluation
# ==========================================================

with open(CSV_FILE, "w", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(header)

    for image_path in tqdm(images):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        start = time.perf_counter()

        # --------------------------
        # YOLO
        # --------------------------
        results = detector.detect(frame)

        person_count = len(results.boxes)

        people_mask, _ = detector.build_people_mask(
            results,
            frame.shape,
        )

        # --------------------------
        # SegFormer
        # --------------------------
        usable_mask = segmentor.detect(frame)

        # --------------------------
        # Crowd Analysis
        # --------------------------
        analysis = analyzer.analyze(
            usable_mask,
            people_mask,
        )

        end = time.perf_counter()

        inference_time = (end - start) * 1000

        fps = 1 / (end - start)

        level = crowd_level(
            analysis["ors"]
        )
        valid_segmentation = (
               "Valid"
                if analysis["usable_pixels"] > 0
                    else "Invalid"
                )

        writer.writerow([
            image_path.name,
            person_count,
            analysis["usable_pixels"],
            analysis["occupied_pixels"],
            analysis["free_pixels"],
            analysis["obstacle_pixels"],
            round(analysis["usi"], 4),
            round(analysis["ors"], 4),
            round(analysis["occupied_ratio"], 4),
            level,
            valid_segmentation, 
            round(inference_time, 2),
            round(fps, 2),
        ])

print("\nEvaluation Complete.")
print(f"Results saved to:\n{CSV_FILE}")