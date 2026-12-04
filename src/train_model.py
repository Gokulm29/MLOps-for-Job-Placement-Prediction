"""
train_model.py
---------------
Trains and compares three classifiers on the Campus Recruitment dataset:
  - Logistic Regression
  - Decision Tree
  - Random Forest

Each model is wrapped together with the preprocessing step (imputation +
scaling + one-hot encoding) inside a single scikit-learn Pipeline. This
means:
  - Preprocessing is fitted ONLY on the training split (no leakage).
  - The saved .joblib file contains everything needed to go from raw
    input -> prediction, so the Streamlit app doesn't need to duplicate
    any preprocessing logic.

Run with:
    python -m src.train_model
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from src import config
from src.data_preprocessing import load_data, clean_data, get_feature_target_split, build_preprocessor


def get_candidate_models() -> dict:
    """
    Returns a dictionary of {model_name: unfitted estimator}.
    Feel free to tweak hyperparameters here as you experiment.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=config.RANDOM_STATE
        ),
    }


def evaluate_model(pipeline: Pipeline, X_test, y_test) -> dict:
    """
    Computes standard classification metrics for a fitted pipeline.
    """
    y_pred = pipeline.predict(X_test)

    # roc_auc needs predicted probabilities for the positive class (1 = Placed)
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    else:
        roc_auc = None

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc,
    }


def train_and_compare():
    # 1. Load and clean the real dataset
    raw_df = load_data()
    df = clean_data(raw_df)
    X, y = get_feature_target_split(df)

    # 2. Train/test split (stratified so both splits keep the same
    #    Placed / Not Placed ratio as the full dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # 3. Train every candidate model, wrapped with the same preprocessor
    results = []
    fitted_pipelines = {}

    for name, model in get_candidate_models().items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", model),
        ])
        # Cross-validation: split the TRAINING data into 5 parts, train on 4,
        # score on the remaining 1, and repeat 5 times.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")

        # Fit on the full training data for the final test-set check
        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_test, y_test)
        metrics["cv_f1_mean"] = cv_scores.mean()
        metrics["cv_f1_std"] = cv_scores.std()
        metrics["model"] = name
        results.append(metrics)
        fitted_pipelines[name] = pipeline

        print(f"\n--- {name} ---")
        print(pd.Series(metrics))
        print(classification_report(y_test, pipeline.predict(X_test), target_names=["Not Placed", "Placed"]))

    # 4. Build comparison table, sorted by the average cross-validation F1.
    #    The test set is NOT used to choose the model.
    comparison_df = pd.DataFrame(results).set_index("model")
    comparison_df = comparison_df.sort_values("cv_f1_mean", ascending=False)

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    comparison_df.to_csv(config.MODEL_COMPARISON_PATH)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (sorted by cross-validation F1):")
    print(comparison_df)
    print("=" * 60)

    # 5. Pick the best model and save it
    best_model_name = comparison_df.index[0]
    best_pipeline = fitted_pipelines[best_model_name]

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_PATH)

    metadata = {
        "best_model": best_model_name,
        "metrics": comparison_df.loc[best_model_name].to_dict(),
        "features_numerical": config.NUMERICAL_FEATURES,
        "features_categorical": config.CATEGORICAL_FEATURES,
    }
    with open(config.MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model: {best_model_name}")
    print(f"Saved trained pipeline to: {config.MODEL_PATH}")
    print(f"Saved metadata to: {config.MODEL_METADATA_PATH}")

    return comparison_df, best_model_name


if __name__ == "__main__":
    train_and_compare()