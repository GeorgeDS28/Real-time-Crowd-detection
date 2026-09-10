"""
===============================================================================
plot_results.py

Generates plots from the benchmarking results (comparison.csv) for 
visualization in the IEEE paper.

Author : George's IEEE Crowd Detection Project
===============================================================================
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# Configuration
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_FILE = PROJECT_ROOT / "evaluation" / "reports" / "comparison.csv"

FIGURE_DIR = PROJECT_ROOT / "evaluation" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Plot style settings
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
COLORS = sns.color_palette("Set2", 8)


# ==============================================================================
# Plotting Functions
# ==============================================================================

def plot_ap_comparison(df: pd.DataFrame, save: bool = True):
    """
    Bar chart comparing AP50_95, AP50, AP75 across models.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = ["AP50_95", "AP50", "AP75"]
    x = df["Model"]
    width = 0.25
    x_pos = range(len(x))

    for i, metric in enumerate(metrics):
        ax.bar(
            [p + i * width for p in x_pos],
            df[metric],
            width=width,
            label=metric,
            color=COLORS[i],
        )

    ax.set_xticks([p + width for p in x_pos])
    ax.set_xticklabels(x, rotation=45, ha="right")
    ax.set_ylabel("AP Score")
    ax.set_title("Average Precision Comparison")
    ax.legend()

    plt.tight_layout()

    if save:
        fig.savefig(FIGURE_DIR / "ap_comparison.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURE_DIR / "ap_comparison.pdf", bbox_inches="tight")

    plt.show()


def plot_fps(df: pd.DataFrame, save: bool = True):
    """
    Bar chart of FPS for each model.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(data=df, x="Model", y="FPS", palette=COLORS, ax=ax)

    ax.set_ylabel("FPS (higher is better)")
    ax.set_title("Inference Speed Comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save:
        fig.savefig(FIGURE_DIR / "fps_comparison.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURE_DIR / "fps_comparison.pdf", bbox_inches="tight")

    plt.show()


def plot_time(df: pd.DataFrame, save: bool = True):
    """
    Bar chart of average inference time per image (ms).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(data=df, x="Model", y="Avg Time (ms)", palette=COLORS, ax=ax)

    ax.set_ylabel("Average Inference Time (ms) (lower is better)")
    ax.set_title("Inference Time per Image")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save:
        fig.savefig(FIGURE_DIR / "time_comparison.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURE_DIR / "time_comparison.pdf", bbox_inches="tight")

    plt.show()


def plot_ap_vs_fps(df: pd.DataFrame, save: bool = True):
    """
    Scatter plot: AP50_95 vs FPS to show the trade-off.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        df["FPS"],
        df["AP50_95"],
        s=200,
        c=range(len(df)),
        cmap="viridis",
        alpha=0.8,
    )

    # Annotate each point with the model name
    for _, row in df.iterrows():
        ax.annotate(
            row["Model"],
            (row["FPS"], row["AP50_95"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("FPS (higher is better)")
    ax.set_ylabel("AP50_95 (higher is better)")
    ax.set_title("AP vs Speed Trade-off")
    ax.grid(True, linestyle="--", alpha=0.6)

    # Optional: add a reference line for ideal performance (top-right)
    # xlim = ax.get_xlim()
    # ylim = ax.get_ylim()
    # ax.plot([xlim[0], xlim[1]], [ylim[1], ylim[0]], 'k--', alpha=0.3)

    plt.tight_layout()

    if save:
        fig.savefig(FIGURE_DIR / "ap_vs_fps.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURE_DIR / "ap_vs_fps.pdf", bbox_inches="tight")

    plt.show()


def plot_all_metrics(df: pd.DataFrame, save: bool = True):
    """
    Combined plot: subplots of all key metrics.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # AP metrics
    ax = axes[0, 0]
    metrics = ["AP50_95", "AP50", "AP75"]
    x = df["Model"]
    width = 0.25
    x_pos = range(len(x))
    for i, metric in enumerate(metrics):
        ax.bar([p + i * width for p in x_pos], df[metric], width, label=metric, color=COLORS[i])
    ax.set_xticks([p + width for p in x_pos])
    ax.set_xticklabels(x, rotation=45, ha="right")
    ax.set_ylabel("AP Score")
    ax.set_title("Average Precision")
    ax.legend()

    # FPS
    ax = axes[0, 1]
    sns.barplot(data=df, x="Model", y="FPS", palette=COLORS, ax=ax)
    ax.set_ylabel("FPS")
    ax.set_title("Speed")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    # Time
    ax = axes[1, 0]
    sns.barplot(data=df, x="Model", y="Avg Time (ms)", palette=COLORS, ax=ax)
    ax.set_ylabel("Time (ms)")
    ax.set_title("Inference Time per Image")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    # AP vs FPS trade-off
    ax = axes[1, 1]
    ax.scatter(df["FPS"], df["AP50_95"], s=150, c=range(len(df)), cmap="viridis", alpha=0.8)
    for _, row in df.iterrows():
        ax.annotate(row["Model"], (row["FPS"], row["AP50_95"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("FPS")
    ax.set_ylabel("AP50_95")
    ax.set_title("AP vs Speed")
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    if save:
        fig.savefig(FIGURE_DIR / "all_metrics.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURE_DIR / "all_metrics.pdf", bbox_inches="tight")

    plt.show()


# ==============================================================================
# Main
# ==============================================================================

def main():
    # Check if CSV exists
    if not CSV_FILE.exists():
        print(f"Error: CSV file not found at {CSV_FILE}")
        print("Please run compare_models.py first.")
        return

    # Load data
    df = pd.read_csv(CSV_FILE)

    # Ensure required columns exist
    required = ["Model", "AP50_95", "AP50", "AP75", "AR100", "FPS", "Avg Time (ms)"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        print(f"Error: Missing columns in CSV: {missing}")
        return

    print(f"Loaded data for {len(df)} models:")
    print(df.to_string(index=False))

    # Generate all plots
    plot_ap_comparison(df, save=True)
    plot_fps(df, save=True)
    plot_time(df, save=True)
    plot_ap_vs_fps(df, save=True)
    plot_all_metrics(df, save=True)

    print("\nAll figures saved to:")
    print(FIGURE_DIR)


if __name__ == "__main__":
    main()