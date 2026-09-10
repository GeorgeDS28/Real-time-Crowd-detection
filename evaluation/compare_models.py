"""
===============================================================================
compare_models.py

Runs inference, COCO evaluation, and speed benchmarking for multiple YOLO
models and prints a comparison table.

Author : George's IEEE Crowd Detection Project
===============================================================================
"""

"""
evaluation/compare_models.py

Runs inference, COCO evaluation, and speed benchmarking for multiple YOLO
models and prints a comparison table.
"""

from pathlib import Path
import pandas as pd

from evaluation.inference import run_inference
from evaluation.evaluator import evaluate
from evaluation.benchmark import benchmark   # now expects a model_path

# ==============================================================================
# Configuration
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"

PREDICTION_DIR = PROJECT_ROOT / "evaluation" / "predictions"

REPORT_DIR = PROJECT_ROOT / "evaluation" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# List of models to benchmark
MODELS = [
    "yolo26n.pt",
     "yolov8n.pt",
     "yolov5n.pt",
     "yolo10n.pt",
]


# ==============================================================================
# Main Comparison Function
# ==============================================================================

def compare_models():
    """
    Run the full pipeline (inference → evaluation → speed) for all models
    and return a pandas DataFrame with the results.
    """
    results = []

    for model_name in MODELS:
        model_path = MODEL_DIR / model_name

        print("\n")
        print("=" * 80)
        print(f"Processing {model_name}")
        print("=" * 80)

        try:
            # -------------------------------------------------------------
            # 1. Inference
            # -------------------------------------------------------------
            run_inference(model_path)

            prediction_file = PREDICTION_DIR / f"{model_path.stem}_predictions.json"

            # -------------------------------------------------------------
            # 2. COCO Evaluation
            # -------------------------------------------------------------
            metrics = evaluate(prediction_file)

            # -------------------------------------------------------------
            # 3. Speed Benchmark (now works with model_path)
            # -------------------------------------------------------------
            speed = benchmark(model_path)   # <<--- fixed: benchmark accepts one argument

            # -------------------------------------------------------------
            # 4. Collect results
            # -------------------------------------------------------------
            results.append({
                "Model": model_path.stem,
                **metrics,                       # already contains AP50_95, etc.
                "FPS": speed["FPS"],
                "Avg Time (ms)": speed["Average Time (ms)"],
            })

        except Exception as e:
            print()
            print("=" * 70)
            print(f"❌ Failed : {model_name}")
            print(e)
            print("=" * 70)
            continue

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Save to CSV
    csv_file = REPORT_DIR / "comparison.csv"
    df.to_csv(csv_file, index=False)

    return df, csv_file


# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    df, csv_path = compare_models()

    print("\n")
    print("=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    # Print the DataFrame in a nicely formatted table
    print(df.to_string(index=False))

    print("\n")
    print("=" * 70)
    print("Comparison Saved")
    print("=" * 70)
    print(f"CSV file : {csv_path}")