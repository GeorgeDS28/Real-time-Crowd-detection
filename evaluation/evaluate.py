from ultralytics import YOLO

MODELS = [
    "yolov5n.pt",
    "yolov8n.pt",
    "yolov9t.pt",
    "yolov10n.pt",
    "yolo26n.pt",
]

DATASET = "coco.yaml"

for model_name in MODELS:

    print("=" * 60)
    print(f"Evaluating {model_name}")
    print("=" * 60)

    model = YOLO(model_name)

    metrics = model.val(
        data=DATASET,
        split="val",
        imgsz=640,
        batch=16,
        device="cpu",
        save_json=True,
        project="evaluation/results",
        name=model_name.replace(".pt", ""),
    )

    print("\nResults")

    print("Precision :", metrics.box.mp)
    print("Recall    :", metrics.box.mr)
    print("mAP50     :", metrics.box.map50)
    print("mAP50-95  :", metrics.box.map)