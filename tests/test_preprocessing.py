"""
test_preprocessing.py
----------------------
Lightweight unit tests for the cleaning and preprocessing logic.

These use a tiny hand-written DataFrame that mimics the real dataset's
column structure - this is ONLY test scaffolding to check the code
works correctly, not the actual project dataset (see data/raw/README.md
for how to get the real Kaggle data).

Run with:
    pytest tests/
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.data_preprocessing import clean_data, get_feature_target_split, build_preprocessor
from src import config


def _sample_df():
    return pd.DataFrame({
        "sl_no": [1, 2, 3, 4],
        "gender": ["M", "F", "M", "F"],
        "ssc_p": [70.0, 60.0, 80.0, 55.0],
        "ssc_b": ["Central", "Others", "Central", "Others"],
        "hsc_p": [65.0, 58.0, 75.0, 50.0],
        "hsc_b": ["Central", "Others", "Central", "Others"],
        "hsc_s": ["Commerce", "Science", "Commerce", "Arts"],
        "degree_p": [68.0, 62.0, 78.0, 55.0],
        "degree_t": ["Comm&Mgmt", "Sci&Tech", "Comm&Mgmt", "Others"],
        "workex": ["Yes", "No", "Yes", "No"],
        "etest_p": [70.0, 60.0, 85.0, 50.0],
        "specialisation": ["Mkt&HR", "Mkt&Fin", "Mkt&HR", "Mkt&Fin"],
        "mba_p": [65.0, 60.0, 72.0, 55.0],
        "salary": [300000, np.nan, 400000, np.nan],
        "status": ["Placed", "Not Placed", "Placed", "Not Placed"],
    })


def test_clean_data_drops_id_and_salary_columns():
    df = clean_data(_sample_df())
    assert config.ID_COLUMN not in df.columns
    assert config.LEAKAGE_COLUMN not in df.columns


def test_clean_data_removes_duplicates():
    df_with_dupe = pd.concat([_sample_df(), _sample_df().iloc[[0]]], ignore_index=True)
    cleaned = clean_data(df_with_dupe)
    assert cleaned.duplicated().sum() == 0


def test_target_split_maps_status_to_binary():
    df = clean_data(_sample_df())
    X, y = get_feature_target_split(df)
    assert set(y.unique()) == {0, 1}
    assert config.TARGET_COLUMN not in X.columns


def test_preprocessor_produces_numeric_matrix():
    df = clean_data(_sample_df())
    X, y = get_feature_target_split(df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == X.shape[0]
