
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config
from src.utils.helper_functions import print_section, ensure_dirs

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": config.FIGURE_DPI})


def _save(fig, filename, desc=""):
    """Save figure to outputs/plots/."""
    ensure_dirs(config.PLOTS_DIR)
    path = os.path.join(config.PLOTS_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=config.FIGURE_DPI)
    plt.close(fig)
    print(f"  📊 Saved: {filename}")
    if desc:
        print(f"     → {desc}")


def plot_correlation_heatmap(cleaned_path=None, top_n=20):
 
    if cleaned_path is None:
        cleaned_path = config.CLEANED_DATA_PATH

    df = pd.read_csv(cleaned_path)

    # Keep only numeric feature columns (not label columns)
    drop_cols = [config.TARGET_COLUMN, "Label_Encoded"]
    num_df = df.drop(columns=drop_cols, errors="ignore").select_dtypes(include=[np.number])

    # Pick top_n most variable features — more interesting to visualise
    top_cols = num_df.var().sort_values(ascending=False).head(top_n).index
    corr = num_df[top_cols].corr()

    # Only show lower triangle (upper triangle is mirror image)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr,
        mask   = mask,
        ax     = ax,
        cmap   = "coolwarm",
        center = 0,
        vmin   = -1,
        vmax   = 1,
        annot  = False,
        linewidths = 0.3,
        cbar_kws   = {"label": "Pearson r", "shrink": 0.8}
    )
    ax.set_title(
        f"Correlation Heatmap — Top {top_n} Features\n"
        "(Red = positive, Blue = negative correlation)",
        fontsize=13, fontweight="bold"
    )
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    ax.tick_params(axis="y", labelsize=8, rotation=0)

    plt.tight_layout()
    _save(fig, "correlation_heatmap.png",
          "Pearson correlation between top numeric features.")

    print(f"\n  Computed correlations for {top_n} most variable features.")
    print("  HOW TO READ: Dark red = strong positive, Dark blue = strong negative.")



def plot_confusion_matrix(y_true, y_pred, label_encoder,
                           model_name="Model", filename=None):
    from sklearn.metrics import confusion_matrix

    ensure_dirs(config.PLOTS_DIR)

    class_names = label_encoder.classes_
    cm = confusion_matrix(y_true, y_pred)

    # Row-normalise to percentages
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_pct = cm.astype(float) / row_sums * 100

    n = len(class_names)
    figsize = max(8, n * 1.2)

    fig, ax = plt.subplots(figsize=(figsize, figsize * 0.85))
    sns.heatmap(
        cm_pct,
        ax           = ax,
        annot        = True,
        fmt          = ".1f",
        cmap         = "Blues",
        xticklabels  = class_names,
        yticklabels  = class_names,
        linewidths   = 0.5,
        cbar_kws     = {"label": "% of True Class", "shrink": 0.8},
        annot_kws    = {"size": 11}
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label",      fontsize=12, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — {model_name}\n"
        "(Values = % of each true class predicted as that column)",
        fontsize=12, fontweight="bold"
    )
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", rotation=0,  labelsize=10)

    plt.tight_layout()

    safe = model_name.lower().replace(" ", "_")
    fname = filename or f"confusion_matrix_{safe}.png"
    _save(fig, fname, f"Confusion matrix for {model_name}.")

    return cm



def run_eda(cleaned_path=None):
    """Run all EDA plots (correlation heatmap only at this stage)."""
    ensure_dirs(config.PLOTS_DIR)
    plot_correlation_heatmap(cleaned_path)




if __name__ == "__main__":
    run_eda()
