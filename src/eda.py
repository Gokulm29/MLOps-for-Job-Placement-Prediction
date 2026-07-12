"""
eda.py
------
Exploratory Data Analysis (EDA) for the Campus Recruitment dataset.

This script:
  1. Loads the raw data.
  2. Prints structure, summary stats, and missing-value counts.
  3. Saves a handful of useful plots to reports/figures/ so you can
     drop them straight into a portfolio README or a slide deck.

Run with:
    python -m src.eda
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")  # safe for headless / server environments
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src import config
from src.data_preprocessing import load_data

sns.set_style("whitegrid")


def print_basic_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATASET SHAPE:", df.shape)
    print("=" * 60)
    print("\nCOLUMN INFO:")
    print(df.info())
    print("\nFIRST 5 ROWS:")
    print(df.head())
    print("\nSUMMARY STATISTICS (numeric columns):")
    print(df.describe())
    print("\nMISSING VALUES PER COLUMN:")
    print(df.isnull().sum())
    print("\nTARGET CLASS BALANCE:")
    print(df[config.TARGET_COLUMN].value_counts())
    print(df[config.TARGET_COLUMN].value_counts(normalize=True).round(3) * 100, "%")


def plot_target_balance(df: pd.DataFrame, out_dir: str) -> None:
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x=config.TARGET_COLUMN, palette="viridis")
    plt.title("Placement Status Distribution")
    plt.xlabel("Status")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "target_balance.png"), dpi=150)
    plt.close()


def plot_numeric_distributions(df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(config.NUMERICAL_FEATURES):
        sns.boxplot(data=df, x=config.TARGET_COLUMN, y=col, ax=axes[i], palette="Set2")
        axes[i].set_title(f"{col} by Placement Status")
    for j in range(len(config.NUMERICAL_FEATURES), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "numeric_features_boxplots.png"), dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    plt.figure(figsize=(7, 6))
    corr = df[config.NUMERICAL_FEATURES].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Between Numeric Features")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()


def plot_categorical_vs_target(df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    for i, col in enumerate(config.CATEGORICAL_FEATURES):
        sns.countplot(data=df, x=col, hue=config.TARGET_COLUMN, ax=axes[i], palette="viridis")
        axes[i].set_title(f"{col} vs Placement")
        axes[i].tick_params(axis="x", rotation=30)
    for j in range(len(config.CATEGORICAL_FEATURES), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "categorical_vs_target.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    df = load_data()
    print_basic_info(df)

    plot_target_balance(df, config.FIGURES_DIR)
    plot_numeric_distributions(df, config.FIGURES_DIR)
    plot_correlation_heatmap(df, config.FIGURES_DIR)
    plot_categorical_vs_target(df, config.FIGURES_DIR)

    print(f"\nSaved 4 plots to: {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
