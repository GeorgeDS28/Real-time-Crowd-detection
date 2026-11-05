"""
Train YOLO26 on yolo26dataset and save as crowd_detect_v2.pt
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ultralytics import YOLO

# Configuration
DATA_YAML = "datasets/yolo26dataset/data.yaml"
MODEL_PATH = "yolo26n.pt"  # Start from YOLO26 nano
OUTPUT_NAME = "crowd_detect_v2"
EPOCHS = 50
IMG_SIZE = 512  # Reduced from 640 to save memory
BATCH_SIZE = 4  # Reduced from 8 to save memory
DEVICE = "cpu"  # Change to "cuda" if you have GPU
WORKERS = 0  # No multiprocessing on CPU

print(f"Training YOLO26 on {DATA_YAML}")
print(f"Starting model: {MODEL_PATH}")
print(f"Output: {OUTPUT_NAME}.pt")
print(f"Epochs: {EPOCHS}")
print(f"Image size: {IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Device: {DEVICE}")
print("-" * 50)

# Load model
model = YOLO(MODEL_PATH)

# Train
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    workers=WORKERS,
    name=OUTPUT_NAME,
    project="runs/detect",
    patience=10,  # Early stopping if no improvement for 10 epochs
    save=True,
    plots=False,  # Disable plots to save memory
    val=True,  # Enable validation
    save_period=5,  # Save every 5 epochs
)

print("\nTraining completed!")
print(f"Best model saved to: runs/detect/{OUTPUT_NAME}/weights/best.pt")

# Copy best model to models directory
import shutil
best_model_path = f"runs/detect/{OUTPUT_NAME}/weights/best.pt"
destination = f"models/{OUTPUT_NAME}.pt"

if Path(best_model_path).exists():
    shutil.copy(best_model_path, destination)
    print(f"Model copied to: {destination}")
else:
    print(f"Warning: Best model not found at {best_model_path}")
