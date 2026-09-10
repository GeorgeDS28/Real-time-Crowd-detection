from pathlib import Path
import time

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "coco2017labels-segments"
    / "coco"
    / "images"
    / "val2017"
)


def benchmark(model_path: Path, num_runs: int = 100):
    """
    Measure average inference time and FPS.
    """

    model = YOLO(model_path)

    image_path = next(IMAGE_DIR.glob("*.jpg"))
    image = cv2.imread(str(image_path))

    # Warm-up
    for _ in range(10):
        model.predict(image, verbose=False)

    start = time.perf_counter()

    for _ in range(num_runs):
        model.predict(image, verbose=False)

    elapsed = time.perf_counter() - start

    avg_time_ms = (elapsed / num_runs) * 1000
    fps = 1000 / avg_time_ms

    return {
        "FPS": round(fps, 2),
        "Average Time (ms)": round(avg_time_ms, 2),
    }



if __name__ == "__main__":
    results = benchmark(PROJECT_ROOT / "models" / "yolo26n.pt")

    print("\n" + "=" * 70)
    print("Benchmark Results")
    print("=" * 70)

    for key, value in results.items():
        print(f"{key:20}: {value}")