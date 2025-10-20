"""
Data utilities for predictive maintenance project.

Helper functions for loading, exploring, and visualizing data.
"""

import os
from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_all_raw() -> Dict[str, pd.DataFrame]:
    """
    Load all CSV and Excel files from data/raw/ directory.

    Returns:
        dict: Dictionary mapping filenames (without extension) to DataFrames
    """
    raw_dir = Path("data/raw")

    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist")
        return {}

    dataframes = {}

    # Load CSV files
    for file_path in raw_dir.glob("*.csv"):
        name = file_path.stem
        try:
            df = pd.read_csv(file_path)
            dataframes[name] = df
            print(f"Loaded {name}.csv: {df.shape[0]} rows, {df.shape[1]} columns")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    # Load Excel files
    for file_path in raw_dir.glob("*.xlsx"):
        name = file_path.stem
        try:
            df = pd.read_excel(file_path)
            dataframes[name] = df
            print(f"Loaded {name}.xlsx: {df.shape[0]} rows, {df.shape[1]} columns")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    if not dataframes:
        print("No CSV or Excel files found in data/raw/")

    return dataframes


def preview(df: pd.DataFrame) -> None:
    """
    Display comprehensive preview of a DataFrame.

    Shows:
    - Shape (rows, columns)
    - Data types
    - First 5 rows
    - Descriptive statistics

    Args:
        df: DataFrame to preview
    """
    print("=" * 80)
    print("SHAPE")
    print("=" * 80)
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print()

    print("=" * 80)
    print("DATA TYPES")
    print("=" * 80)
    print(df.dtypes)
    print()

    print("=" * 80)
    print("FIRST 5 ROWS")
    print("=" * 80)
    print(df.head())
    print()

    print("=" * 80)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 80)

    # Check if there are any datetime columns
    datetime_cols = df.select_dtypes(include=['datetime64']).columns

    if len(datetime_cols) > 0:
        print(df.describe(include='all', datetime_is_numeric=True))
    else:
        print(df.describe(include='all'))
    print()


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a missing value report for a DataFrame.

    Args:
        df: DataFrame to analyze

    Returns:
        DataFrame with columns: column, missing_count, missing_percentage
    """
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100

    report = pd.DataFrame({
        'column': df.columns,
        'missing_count': missing_count.values,
        'missing_percentage': missing_percentage.values
    })

    # Sort by missing count descending
    report = report.sort_values('missing_count', ascending=False)
    report = report.reset_index(drop=True)

    # Only show columns with missing values
    report = report[report['missing_count'] > 0]

    if len(report) == 0:
        print("No missing values found!")
        return pd.DataFrame(columns=['column', 'missing_count', 'missing_percentage'])

    return report


def save_fig(fig: plt.Figure, name: str) -> None:
    """
    Save a matplotlib figure to reports/ directory.

    Args:
        fig: Matplotlib figure object
        name: Filename (without extension)
    """
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    filepath = reports_dir / f"{name}.png"
    fig.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {filepath}")
