
import os
import joblib
import numpy as np
import pandas as pd


def save_model(model, filepath):
    """Save a trained sklearn model to disk using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"   Model saved → {filepath}")


def load_model(filepath):
    """Load a saved sklearn model from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Model not found: {filepath}\n"
            "Run main.py first to train the models."
        )
    model = joblib.load(filepath)
    print(f"   Model loaded ← {filepath}")
    return model


def save_report(text, filepath):
    """Save a text report to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        f.write(text)
    print(f"   Report saved → {filepath}")


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title.upper()}")
    print("=" * 60)


def summarise_df(df, name="DataFrame"):
    """Print a quick summary of a DataFrame."""
    print(f"\n   {name}")
    print(f"     Rows       : {df.shape[0]:,}")
    print(f"     Columns    : {df.shape[1]}")
    print(f"     Missing    : {df.isnull().sum().sum():,}")
    print(f"     Duplicates : {df.duplicated().sum():,}")


def count_infinite(df):
    """Count total infinite values in a DataFrame."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    return int(np.isinf(df[num_cols]).sum().sum())


def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def class_distribution(series):
    """Return a DataFrame of class counts and percentages."""
    counts = series.value_counts().reset_index()
    counts.columns = ["Label", "Count"]
    counts["Percentage"] = (counts["Count"] / counts["Count"].sum() * 100).round(2)
    return counts
