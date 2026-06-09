
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import config
from src.utils.helper_functions import save_model, print_section


def train_random_forest(X_train, y_train):

    n_classes = len(np.unique(y_train))

    print(f"""
  Training on : {X_train.shape[0]:,} samples, {X_train.shape[1]} features
  Classes     : {n_classes}
  Trees       : {config.N_ESTIMATORS}
  Class weight: balanced  (handles DDoS imbalance automatically)
  n_jobs      : -1        (uses all CPU cores → faster)
    """)

    rf_model = RandomForestClassifier(
        n_estimators     = config.N_ESTIMATORS,
        random_state     = config.RANDOM_STATE,
        class_weight     = "balanced",   # important for imbalanced DDoS class
        max_features     = "sqrt",       # sqrt(n_features) per split
        min_samples_leaf = 2,
        n_jobs           = -1
    )

    rf_model.fit(X_train, y_train)
    print("   Training done!")

    # Training accuracy
    train_preds = rf_model.predict(X_train)
    train_acc   = accuracy_score(y_train, train_preds) * 100
    print(f"\n  Training Accuracy: {train_acc:.4f}%")
    print("  (High training accuracy is normal for Random Forest)")

    save_model(rf_model, config.RF_MODEL_PATH)

    return rf_model


if __name__ == "__main__":
    print("Import this file in main.py — do not run directly.")
