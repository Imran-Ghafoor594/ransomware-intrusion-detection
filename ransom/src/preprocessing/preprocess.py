
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

import config
from src.utils.helper_functions import (
    print_section, summarise_df, count_infinite,
    ensure_dirs, class_distribution
)


def run_preprocessing():
  

    ensure_dirs(os.path.dirname(config.CLEANED_DATA_PATH))
    print_section("Step 1: Loading Dataset")

    print(f"\n  Loading: {config.RAW_DATA_PATH}")
    df = pd.read_csv(config.RAW_DATA_PATH, low_memory=False)

    # Strip whitespace from column names (common issue in IDS datasets)
    df.columns = df.columns.str.strip()

    print(f"  Loaded successfully!")
    summarise_df(df, "friday.csv")

    print_section("Step 2: Dataset Information")

    print(f"\n  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")

    print(f"\n  Columns ({df.shape[1]} total):")
    for col in df.columns:
        print(f"    - {col}")

    print(f"\n  Class Labels (unique values in '{config.TARGET_COLUMN}'):")
    if config.TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"Column '{config.TARGET_COLUMN}' not found!\n"
            f"Available: {list(df.columns)}"
        )

    dist = class_distribution(df[config.TARGET_COLUMN])
    print(dist.to_string(index=False))

    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    print(f"\n  Missing values:")
    if len(missing_cols) == 0:
        print("    None ")
    else:
        print(missing_cols.to_string())

    print(f"\n  Duplicate rows: {df.duplicated().sum():,}")

   
    print_section("Step 3: Remove Duplicates")

    before = len(df)
    df = df.drop_duplicates()
    print(f"  Removed {before - len(df):,} duplicates. Rows now: {len(df):,}")


    print_section("Step 4: Handle Missing Values")

    num_cols = df.select_dtypes(include=[np.number]).columns
    filled = df[num_cols].isnull().sum().sum()
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    print(f"  Filled {filled:,} missing values with column medians.")


    print_section("Step 5: Handle Infinite Values")

    inf_count = count_infinite(df)
    print(f"  Found {inf_count:,} infinite values.")
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=num_cols)
    print(f"  Dropped {before - len(df):,} rows with inf values. Rows now: {len(df):,}")

    print_section("Step 6: Encode Labels")

    # LabelEncoder converts text → integer:
    # BENIGN → 0, Botnet → 1, Botnet - Attempted → 2, DDoS → 3, Portscan → 4
    le = LabelEncoder()
    df["Label_Encoded"] = le.fit_transform(df[config.TARGET_COLUMN])

    print("\n  Label Encoding Map:")
    for i, name in enumerate(le.classes_):
        count = (df[config.TARGET_COLUMN] == name).sum()
        print(f"    {i}  →  {name:<25} ({count:,} samples)")

   
    print_section("Step 7: Feature Selection")

    # Drop label columns and any non-numeric columns
    drop_cols = [config.TARGET_COLUMN, "Label_Encoded"]
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    non_numeric = [c for c in non_numeric if c not in drop_cols]
    if non_numeric:
        print(f"  Dropping non-numeric columns: {non_numeric}")
        drop_cols += non_numeric

    # Drop zero-variance columns (all same value → useless)
    candidates = [c for c in df.columns if c not in drop_cols]
    zero_var = [c for c in candidates if df[c].nunique() <= 1]
    if zero_var:
        print(f"  Dropping zero-variance columns: {zero_var}")
        drop_cols += zero_var

    X = df.drop(columns=drop_cols)
    y = df["Label_Encoded"]
    feature_names = list(X.columns)

    print(f"\n  Features selected: {len(feature_names)}")
    print(f"  Target classes   : {len(le.classes_)}")

 
    print_section("Step 8: Standardise Features")

    # StandardScaler: each feature gets mean=0, std=1
    # This prevents large-valued features from dominating the model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

    print("   All features scaled to mean=0, std=1")


    print_section("Step 9: Train/Test Split (80% / 20%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size    = config.TEST_SIZE,
        random_state = config.RANDOM_STATE,
        stratify     = y   # ensures each class is proportional in both sets
    )

    print(f"\n  Training samples : {len(X_train):,}")
    print(f"  Testing  samples : {len(X_test):,}")

    print("\n  Class distribution in training set:")
    label_map = dict(enumerate(le.classes_))
    dist_train = class_distribution(y_train.map(label_map))
    print(dist_train.to_string(index=False))

    
    print_section("Step 10: Save Cleaned Dataset")

    cleaned = X_scaled.copy()
    cleaned["Label_Encoded"]     = y.values
    cleaned[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].values
    cleaned.to_csv(config.CLEANED_DATA_PATH, index=False)

    print(f"   Saved → {config.CLEANED_DATA_PATH}")
    print(f"     Shape : {cleaned.shape}")


    return X_train, X_test, y_train, y_test, le, feature_names


if __name__ == "__main__":
    run_preprocessing()
