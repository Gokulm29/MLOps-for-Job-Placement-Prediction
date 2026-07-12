"""
config.py
---------
Central place for file paths and constants used across the project.

Keeping these in one file means if you ever move the dataset or rename
a folder, you only need to change it here instead of hunting through
every script.
"""

import os

# ---------------------------------------------------------------------
# Base directory = the project root (one level above this "src" folder)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Placement_Data_Full_Class.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")

# ---------------------------------------------------------------------
# Model / artifact paths
# ---------------------------------------------------------------------
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model_pipeline.joblib")
MODEL_METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

# ---------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
MODEL_COMPARISON_PATH = os.path.join(REPORTS_DIR, "model_comparison.csv")

# ---------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------
TARGET_COLUMN = "status"

# Dropped because it's just a row index, not a real feature
ID_COLUMN = "sl_no"

# Dropped for the classification task: salary is only known AFTER a
# student is placed, so using it as a model input would be data leakage
# (the model would "cheat" by seeing information from the future).
LEAKAGE_COLUMN = "salary"

CATEGORICAL_FEATURES = [
    "gender",
    "ssc_b",
    "hsc_b",
    "hsc_s",
    "degree_t",
    "workex",
    "specialisation",
]

NUMERICAL_FEATURES = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
