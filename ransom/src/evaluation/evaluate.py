
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)

import config
from src.utils.helper_functions import save_report, print_section, ensure_dirs
from src.eda.eda import plot_confusion_matrix


def compute_metrics(y_true, y_pred, model_name="Model"):
    """Compute and print accuracy, precision, recall, F1."""
    acc  = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100
    rec  = recall_score(y_true, y_pred,    average="weighted", zero_division=0) * 100
    f1   = f1_score(y_true, y_pred,        average="weighted", zero_division=0) * 100

    print(f"\n  {model_name} — Test Set Results")
    print(f"  {'─'*45}")
    print(f"  Accuracy            : {acc:.4f}%")
    print(f"  Precision (weighted): {prec:.4f}%")
    print(f"  Recall    (weighted): {rec:.4f}%")
    print(f"  F1-Score  (weighted): {f1:.4f}%")
    print(f"  {'─'*45}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def full_report(y_true, y_pred, label_encoder, model_name="Model"):
    """Print per-class classification report."""
    report = classification_report(
        y_true, y_pred,
        target_names = label_encoder.classes_,
        zero_division = 0
    )
    print(f"\n   Per-Class Report — {model_name}")
    print("  " + "─" * 65)
    for line in report.splitlines():
        print("  " + line)
    print("  " + "─" * 65)
    return report


def compare_models(metrics_rf, metrics_lr):
    """Print side-by-side comparison and declare winner."""
    print_section("Model Comparison: RF vs Logistic Regression")

    keys   = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision (W)", "Recall (W)", "F1-Score (W)"]

    rf_wins = 0
    lr_wins = 0

    print(f"\n  {'Metric':<22} {'Random Forest':>15} {'Logistic Reg.':>15}  Winner")
    print("  " + "─" * 60)

    for key, label in zip(keys, labels):
        rv = metrics_rf[key]
        lv = metrics_lr[key]
        if rv > lv:
            winner = " RF"
            rf_wins += 1
        elif lv > rv:
            winner = " LR"
            lr_wins += 1
        else:
            winner = "TIE"
        print(f"  {label:<22} {rv:>14.4f}% {lv:>14.4f}%  {winner}")

    print("  " + "─" * 60)
    print(f"\n  Random Forest wins  : {rf_wins} / {len(keys)}")
    print(f"  Logistic Reg. wins  : {lr_wins} / {len(keys)}")


def plot_comparison_chart(metrics_rf, metrics_lr):
    """Bar chart comparing RF vs LR on all metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dirs(config.PLOTS_DIR)

    keys   = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    rf_vals = [metrics_rf[k] for k in keys]
    lr_vals = [metrics_lr[k] for k in keys]

    x = range(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar([i - w/2 for i in x], rf_vals, w,
                label="Random Forest",      color="#2196F3", edgecolor="white", alpha=0.9)
    b2 = ax.bar([i + w/2 for i in x], lr_vals, w,
                label="Logistic Regression", color="#FF9800", edgecolor="white", alpha=0.9)

    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{bar.get_height():.2f}%",
            ha="center", fontsize=9, fontweight="bold"
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title(
        "Model Comparison: Random Forest vs Logistic Regression\n"
        "Dataset: friday.csv  |  Classes: BENIGN, Botnet, Botnet-Attempted, DDoS, Portscan",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "model_comparison.png")
    fig.savefig(path, bbox_inches="tight", dpi=config.FIGURE_DPI)
    plt.close(fig)
    print(f"   Saved: model_comparison.png")


def run_evaluation(rf_model, lr_model, X_test, y_test, label_encoder):
   
    print_section("Model Evaluation")
    ensure_dirs(config.PLOTS_DIR, config.REPORTS_DIR)

    report_text  = "=" * 65 + "\n"
    report_text += "MULTI-CLASS NETWORK INTRUSION DETECTION — EVALUATION REPORT\n"
    report_text += f"Dataset : friday.csv\n"
    report_text += f"Classes : {list(label_encoder.classes_)}\n"
    report_text += "=" * 65 + "\n\n"

    # ── Random Forest ─────────────────────────────────────────
    rf_preds   = rf_model.predict(X_test)
    metrics_rf = compute_metrics(y_test, rf_preds, "Random Forest")
    rf_report  = full_report(y_test, rf_preds, label_encoder, "Random Forest")
    plot_confusion_matrix(
        y_test, rf_preds, label_encoder,
        "Random Forest", "confusion_matrix_random_forest.png"
    )

    report_text += "RANDOM FOREST\n" + "─" * 40 + "\n" + rf_report + "\n\n"

    # ── Logistic Regression ────────────────────────────────────
    lr_preds   = lr_model.predict(X_test)
    metrics_lr = compute_metrics(y_test, lr_preds, "Logistic Regression")
    lr_report  = full_report(y_test, lr_preds, label_encoder, "Logistic Regression")
    plot_confusion_matrix(
        y_test, lr_preds, label_encoder,
        "Logistic Regression", "confusion_matrix_logistic_regression.png"
    )

    report_text += "LOGISTIC REGRESSION\n" + "─" * 40 + "\n" + lr_report + "\n\n"

    # ── Comparison ────────────────────────────────────────────
    compare_models(metrics_rf, metrics_lr)
    plot_comparison_chart(metrics_rf, metrics_lr)

    # Comparison table in report
    report_text += "COMPARISON TABLE\n" + "─" * 40 + "\n"
    for k in ["accuracy", "precision", "recall", "f1"]:
        report_text += (
            f"  {k.capitalize():<15} "
            f"RF: {metrics_rf[k]:.4f}%   "
            f"LR: {metrics_lr[k]:.4f}%\n"
        )

    save_report(report_text, config.REPORT_PATH)

    

    return {"Random Forest": metrics_rf, "Logistic Regression": metrics_lr}


if __name__ == "__main__":
    print("Import this file in main.py — do not run directly.")
