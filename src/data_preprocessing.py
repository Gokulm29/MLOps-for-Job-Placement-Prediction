"""
data_preprocessing.py
----------------------
Everything related to loading and cleaning the raw Kaggle dataset,
plus building the scikit-learn preprocessing pipeline (encoding +
scaling) that will later be chained with a model.

Run directly to sanity-check the pipeline on the real CSV:
    python src/data_preprocessing.py
"""

import os
import sys

# Allow running this file either as "python -m src.data_preprocessing"
# (recommended) or directly as "python src/data_preprocessing.py"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src import config


def load_data(path: str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw Campus Recruitment CSV downloaded from Kaggle.

    Raises a clear, friendly error if the file hasn't been downloaded yet,
    instead of a confusing pandas traceback.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nCould not find the dataset at: {path}\n"
            "This project uses the REAL Kaggle 'Campus Recruitment' dataset.\n"
            "Please download it first - see data/raw/README.md for instructions.\n"
            "Kaggle link: https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement\n"
        )
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning steps:
      1. Drop the row-index column (sl_no) - it carries no information.
      2. Drop duplicate rows, if any.
      3. Drop the 'salary' column - only populated for placed students,
         so it would leak the answer straight into the model.
      4. Standardize the target column's text values.
    """
    df = df.copy()

    # 1. Drop ID column if present
    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    # 2. Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"Removed {before - after} duplicate row(s).")

    # 3. Drop the leakage column (salary) if present
    if config.LEAKAGE_COLUMN in df.columns:
        df = df.drop(columns=[config.LEAKAGE_COLUMN])

    # 4. Clean up the target column text (strip whitespace, consistent case)
    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].astype(str).str.strip()

    return df


def get_feature_target_split(df: pd.DataFrame):
    """
    Split a cleaned dataframe into X (features) and y (target, encoded
    as 0/1: Not Placed -> 0, Placed -> 1).
    """
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN].map({"Not Placed": 0, "Placed": 1})

    if y.isna().any():
        raise ValueError(
            "Unexpected value(s) found in the target column. "
            "Expected only 'Placed' or 'Not Placed'."
        )
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing pipeline:
      - Numerical features: impute missing values with the median,
        then scale with StandardScaler (mean=0, std=1). Scaling matters
        most for Logistic Regression; tree-based models don't strictly
        need it, but it doesn't hurt them either.
      - Categorical features: impute missing values with the most
        frequent category, then One-Hot Encode them into 0/1 columns.

    Returns an UNFITTED ColumnTransformer - fitting happens later inside
    the full model Pipeline, using only the training data (never the
    test data), to avoid data leakage.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, config.NUMERICAL_FEATURES),
        ("cat", categorical_transformer, config.CATEGORICAL_FEATURES),
    ])

    return preprocessor


if __name__ == "__main__":
    raw_df = load_data()
    print(f"Loaded raw data: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")

    cleaned_df = clean_data(raw_df)
    print(f"Cleaned data: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns")

    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)
    cleaned_df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    print(f"Saved cleaned data to: {config.PROCESSED_DATA_PATH}")

    X, y = get_feature_target_split(cleaned_df)
    print(f"Features shape: {X.shape}, Target distribution:\n{y.value_counts()}")
