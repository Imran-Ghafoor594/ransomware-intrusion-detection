
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import config
from src.utils.helper_functions import save_model, print_section


def train_logistic_regression(X_train, y_train):

    n_classes = len(np.unique(y_train))

    print(f"""
  Training on  : {X_train.shape[0]:,} samples, {X_train.shape[1]} features
  Classes      : {n_classes}
  Solver       : saga  (fast for large multi-class datasets)
  Max iter     : {config.MAX_ITER}
  Class weight : balanced  (handles DDoS imbalance)
    """)

    lr_model = LogisticRegression(
        solver       = "saga",
        max_iter     = config.MAX_ITER,
        random_state = config.RANDOM_STATE,
        class_weight = "balanced",
        C            = 1.0
    )

    lr_model.fit(X_train, y_train)
    print("  Training done!")

    # Training accuracy
    train_preds = lr_model.predict(X_train)
    train_acc   = accuracy_score(y_train, train_preds) * 100
    print(f"\n  Training Accuracy: {train_acc:.4f}%")

    save_model(lr_model, config.LR_MODEL_PATH)

    return lr_model


if __name__ == "__main__":
    print("Import this file in main.py — do not run directly.")
