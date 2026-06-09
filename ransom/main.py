# =============================================================
# main.py — Run the Full Pipeline
# Project: Multi-Class Network Intrusion Detection
# Dataset: friday.csv
# Classes: BENIGN, Botnet-Attempted, Botnet, Portscan, DDoS
# =============================================================
# HOW TO RUN:
#   python main.py
#
# BEFORE RUNNING:
#   1. pip install -r requirements.txt
#   2. Place friday.csv in data/raw/friday.csv
#      OR update RAW_DATA_PATH in config.py
# =============================================================

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.utils.helper_functions import print_section, ensure_dirs
from src.preprocessing.preprocess   import run_preprocessing
from src.eda.eda                     import run_eda
from src.models.random_forest        import train_random_forest
from src.models.logistic_regression  import train_logistic_regression
from src.evaluation.evaluate         import run_evaluation


def main():
    print("\n" + "█" * 62)
    print("█  MULTI-CLASS NETWORK INTRUSION DETECTION               █")
    print("█  Dataset : friday.csv                                  █")
    print("█  Classes : BENIGN | Botnet | Botnet-Attempted          █")
    print("█           | Portscan | DDoS                            █")
    print("█  Models  : Random Forest + Logistic Regression         █")
    print("█" * 62)

    ensure_dirs(config.MODELS_DIR, config.PLOTS_DIR, config.REPORTS_DIR)

    # ── Check dataset exists ────────────────────────────────────
    if not os.path.exists(config.RAW_DATA_PATH):
        print(f"""
  ❌  Dataset not found at:
      {config.RAW_DATA_PATH}

  Please place friday.csv in data/raw/
  OR update RAW_DATA_PATH in config.py with the correct path.
        """)
        sys.exit(1)

    t_total = time.time()

    # ── STAGE 1: Preprocessing ──────────────────────────────────
    print_section("STAGE 1 — Preprocessing")
    t = time.time()
    X_train, X_test, y_train, y_test, le, features = run_preprocessing()
    print(f"\n  ⏱  Done in {time.time()-t:.1f}s")

    # ── STAGE 2: EDA ────────────────────────────────────────────
    print_section("STAGE 2 — EDA (Correlation Heatmap)")
    t = time.time()
    run_eda()
    print(f"\n  ⏱  Done in {time.time()-t:.1f}s")

    # ── STAGE 3: Train Random Forest ────────────────────────────
    print_section("STAGE 3 — Train Random Forest")
    t = time.time()
    rf_model = train_random_forest(X_train, y_train)
    print(f"\n  ⏱  Done in {time.time()-t:.1f}s")

    # ── STAGE 4: Train Logistic Regression ─────────────────────
    print_section("STAGE 4 — Train Logistic Regression")
    t = time.time()
    lr_model = train_logistic_regression(X_train, y_train)
    print(f"\n  ⏱  Done in {time.time()-t:.1f}s")

    # ── STAGE 5: Evaluate & Compare ─────────────────────────────
    print_section("STAGE 5 — Evaluate & Compare")
    t = time.time()
    run_evaluation(rf_model, lr_model, X_test, y_test, le)
    print(f"\n  ⏱  Done in {time.time()-t:.1f}s")

    # ── Summary ─────────────────────────────────────────────────
    print(f"""
  ✅  PIPELINE COMPLETE  ({time.time()-t_total:.0f}s total)

  📁 Output files:
     Cleaned data   : {config.CLEANED_DATA_PATH}
     RF model       : {config.RF_MODEL_PATH}
     LR model       : {config.LR_MODEL_PATH}
     Report         : {config.REPORT_PATH}
     Plots          : {config.PLOTS_DIR}/

  🌐 Streamlit app:
     streamlit run streamlit_app.py

  📓 Notebook:
     jupyter notebook notebooks/full_project_notebook.ipynb
    """)


if __name__ == "__main__":
    main()
