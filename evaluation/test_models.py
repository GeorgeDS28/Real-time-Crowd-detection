from ultralytics import YOLO

models = [
    "yolov8n.pt",
    "yolov10n.pt",
    "yolo26n.pt"
]

for model_name in models:
    print(f"\nLoading {model_name}...")
    model = YOLO(model_name)
    print("✓ Loaded successfully")