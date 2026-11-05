"""
Fine-tune crowd_detect_v2.pt on Mall dataset.
Combines crowd detection knowledge with mall domain knowledge.
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from ultralytics import YOLO

# Configuration
DATA_YAML = "datasets/Mall dataset.v1i.yolov11/data.yaml"  # Mall dataset
MODEL_PATH = "models/crowd_detect_v2.pt"  # Start from crowd_detect_v2
OUTPUT_NAME = "crowd_detect_v2_mall"
EPOCHS = 30  # Fewer epochs for fine-tuning
IMG_SIZE = 640
BATCH_SIZE = 16
DEVICE = "cpu"  # Change to "cuda" if using GPU

print(f"Fine-tuning {MODEL_PATH} on Mall dataset")
print(f"Output: {OUTPUT_NAME}.pt")
print(f"Epochs: {EPOCHS}")
print(f"Device: {DEVICE}")
print("-" * 50)

# Load the crowd_detect_v2 model
model = YOLO(MODEL_PATH)

# Fine-tune on mall dataset
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    name=OUTPUT_NAME,
    project="runs/detect",
    patience=5,  # Lower patience for fine-tuning
    save=True,
    plots=True,
    lr0=0.0001,  # Lower learning rate for fine-tuning
)

print("\nFine-tuning completed!")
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
