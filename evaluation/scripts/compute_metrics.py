"""
Compute summary statistics from system_results.csv
"""

from pathlib import Path
import pandas as pd

# =====================================================
# Paths
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = PROJECT_ROOT / "evaluation" / "csv" / "system_results.csv"

OUTPUT_FILE = PROJECT_ROOT / "evaluation" / "csv" / "summary_metrics.txt"

# =====================================================
# Read CSV
# =====================================================

df = pd.read_csv(CSV_FILE)

# =====================================================
# Basic Statistics
# =====================================================

total_images = len(df)

valid_df = df[df["valid_segmentation"] == "Valid"]

invalid_df = df[df["valid_segmentation"] == "Invalid"]

valid_images = len(valid_df)

invalid_images = len(invalid_df)

success_rate = (valid_images / total_images) * 100

# =====================================================
# Compute Metrics (Valid images only)
# =====================================================

summary = {

    "Total Images": total_images,

    "Valid Segmentations": valid_images,

    "Invalid Segmentations": invalid_images,

    "Segmentation Success Rate (%)": round(success_rate,2),

    "Average Person Count": round(valid_df["person_count"].mean(),2),

    "Average USI": round(valid_df["USI"].mean(),4),

    "Average ORS": round(valid_df["ORS"].mean(),4),

    "Average Occupied Ratio": round(valid_df["occupied_ratio"].mean(),4),

    "Average Inference Time (ms)": round(valid_df["inference_time_ms"].mean(),2),

    "Average FPS": round(valid_df["fps"].mean(),2),

    "Maximum Person Count": int(valid_df["person_count"].max()),

    "Minimum Person Count": int(valid_df["person_count"].min()),

    "Maximum ORS": round(valid_df["ORS"].max(),4),

    "Minimum ORS": round(valid_df["ORS"].min(),4),

}

# =====================================================
# Crowd Distribution
# =====================================================

crowd_distribution = valid_df["crowd_level"].value_counts()

# =====================================================
# Print
# =====================================================

print("\n========== SUMMARY ==========\n")

for k, v in summary.items():
    print(f"{k:35}: {v}")

print("\nCrowd Level Distribution\n")

print(crowd_distribution)

# =====================================================
# Save
# =====================================================

with open(OUTPUT_FILE, "w") as f:

    f.write("SYSTEM EVALUATION SUMMARY\n\n")

    for k, v in summary.items():
        f.write(f"{k}: {v}\n")

    f.write("\nCrowd Level Distribution\n")

    f.write(str(crowd_distribution))

print(f"\nSaved summary to:\n{OUTPUT_FILE}")