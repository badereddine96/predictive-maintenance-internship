#!/usr/bin/env python3
"""
Train predictive maintenance model from processed data.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --outdir reports/ --model models/best_model.joblib
"""

import os
import sys
import argparse
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)

# Import path utilities
from utils_paths import get_paths, ensure_dirs

# Suppress warnings
warnings.filterwarnings('ignore')

# Set environment variables for memory safety
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# Constants
RANDOM_STATE = 42
TARGET_COL = 'target'


def load_data(proc_dir: Path) -> pd.DataFrame:
    """
    Load processed data, auto-detecting parquet or csv.

    Args:
        proc_dir: Processed data directory

    Returns:
        DataFrame with processed data
    """
    parquet_path = proc_dir / 'model_input.parquet'
    csv_path = proc_dir / 'model_input.csv'

    if parquet_path.exists():
        print(f"Loading data from: {parquet_path}")
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        print(f"Loading data from: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"No model_input file found in {proc_dir}\n"
            f"Expected: {parquet_path} or {csv_path}"
        )

    print(f"✓ Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target variable from FaultType.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with target column added
    """
    if 'FaultType' in df.columns:
        df[TARGET_COL] = (df['FaultType'].notna() & (df['FaultType'] != 'None')).astype(int)
        print(f"✓ Target created from FaultType")
    elif 'PassFail' in df.columns:
        df[TARGET_COL] = (df['PassFail'] == 'FAIL').astype(int)
        print(f"✓ Target created from PassFail")
    else:
        raise ValueError("Cannot create target: no FaultType or PassFail column found")

    # Print class distribution
    counts = df[TARGET_COL].value_counts()
    print(f"\nTarget distribution:")
    for cls, count in counts.items():
        pct = count / len(df) * 100
        print(f"  Class {cls}: {count:,} ({pct:.2f}%)")

    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Separate features and target, identify column types.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (X, y, numeric_features, categorical_features)
    """
    # Columns to exclude from features
    exclude_cols = [
        TARGET_COL, 'FaultType', 'PassFail', 'DefectType', 'Resolution',
        'Comments', 'Notes', 'PartsReplaced',
        'Date', 'AlertTimestamp', 'EventTimestamp', 'Timestamp', 'timestamp',
        'ScheduledDate', 'ActualDate', 'InspectionTime'
    ]

    feature_cols = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    # Identify column types
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    print(f"\n✓ Features prepared:")
    print(f"  Total features: {len(feature_cols)}")
    print(f"  Numeric: {len(numeric_features)}")
    print(f"  Categorical: {len(categorical_features)}")

    return X, y, numeric_features, categorical_features


def build_pipeline(numeric_features: list, categorical_features: list) -> Pipeline:
    """
    Build preprocessing and model pipeline.

    Args:
        numeric_features: List of numeric column names
        categorical_features: List of categorical column names

    Returns:
        Sklearn Pipeline
    """
    # Numeric transformer
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical transformer
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )

    # Full pipeline with classifier
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=1  # Memory safe
        ))
    ])

    print("\n✓ Pipeline created:")
    print(f"  Numeric: SimpleImputer(median) → StandardScaler")
    print(f"  Categorical: SimpleImputer(most_frequent) → OneHotEncoder")
    print(f"  Classifier: LogisticRegression(balanced)")

    return pipeline


def train_test_split_data(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Perform stratified train/test split.

    Args:
        X: Features
        y: Target

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print(f"\n✓ Train/test split (80/20, stratified):")
    print(f"  Training set: {len(X_train):,} samples")
    print(f"  Test set: {len(X_test):,} samples")

    # Print class balance
    print(f"\n  Train class balance:")
    for cls, count in y_train.value_counts().items():
        pct = count / len(y_train) * 100
        print(f"    Class {cls}: {count:,} ({pct:.2f}%)")

    print(f"\n  Test class balance:")
    for cls, count in y_test.value_counts().items():
        pct = count / len(y_test) * 100
        print(f"    Class {cls}: {count:,} ({pct:.2f}%)")

    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """
    Calculate comprehensive classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities

    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, y_proba)),
        'pr_auc': float(average_precision_score(y_true, y_proba))
    }

    return metrics


def save_metrics(metrics: dict, metadata: dict, output_path: Path) -> None:
    """
    Save metrics and metadata to JSON.

    Args:
        metrics: Dictionary of metric values
        metadata: Additional metadata
        output_path: Path to save JSON file
    """
    output_data = {
        'model_type': 'LogisticRegression',
        'training_date': datetime.now().isoformat(),
        'random_state': RANDOM_STATE,
        'test_metrics': metrics,
        **metadata
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Metrics saved to: {output_path}")


def plot_evaluation(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray,
                     output_dir: Path) -> None:
    """
    Generate and save evaluation plots.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
        output_dir: Directory to save plots
    """
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette('husl')

    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, hspace=0.3, wspace=0.3)

    # 1. ROC Curve
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.4f})')
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontsize=11)
    ax1.set_ylabel('True Positive Rate', fontsize=11)
    ax1.set_title('ROC Curve', fontsize=12, fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)

    # 2. Precision-Recall Curve
    ax2 = fig.add_subplot(gs[0, 1])
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    baseline = y_true.sum() / len(y_true)

    ax2.plot(recall, precision, color='green', lw=2, label=f'PR (AP = {pr_auc:.4f})')
    ax2.axhline(y=baseline, color='navy', linestyle='--', label=f'Baseline ({baseline:.4f})')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall', fontsize=11)
    ax2.set_ylabel('Precision', fontsize=11)
    ax2.set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(alpha=0.3)

    # 3. Confusion Matrix
    ax3 = fig.add_subplot(gs[0, 2])
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Fault', 'Fault'])
    disp.plot(ax=ax3, cmap='Blues', values_format='d')
    ax3.set_title('Confusion Matrix', fontsize=12, fontweight='bold')

    plt.suptitle('Model Evaluation - Logistic Regression', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()

    # Save
    output_path = output_dir / 'model_evaluation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Evaluation plots saved to: {output_path}")


def main():
    """Main training pipeline."""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train predictive maintenance model')
    parser.add_argument('--outdir', type=str, default='reports/',
                        help='Output directory for reports (default: reports/)')
    parser.add_argument('--model', type=str, default='models/best_model.joblib',
                        help='Path to save trained model (default: models/best_model.joblib)')
    args = parser.parse_args()

    print("=" * 80)
    print("PREDICTIVE MAINTENANCE MODEL TRAINING")
    print("=" * 80)

    # Get project paths
    paths = get_paths()
    proc_dir = paths['PROC_DIR']
    models_dir = paths['MODELS_DIR']
    reports_dir = paths['REPORTS_DIR']

    # Use CLI args if provided (relative to project root)
    if args.outdir != 'reports/':
        reports_dir = paths['ROOT'] / args.outdir
    if args.model != 'models/best_model.joblib':
        model_path = paths['ROOT'] / args.model
    else:
        model_path = models_dir / 'best_model.joblib'

    # Ensure directories exist
    ensure_dirs([models_dir, reports_dir])

    # 1. Load data
    print("\n" + "=" * 80)
    print("1. DATA LOADING")
    print("=" * 80)
    df = load_data(proc_dir)

    # 2. Create target
    print("\n" + "=" * 80)
    print("2. TARGET CREATION")
    print("=" * 80)
    df = create_target(df)

    # 3. Prepare features
    print("\n" + "=" * 80)
    print("3. FEATURE PREPARATION")
    print("=" * 80)
    X, y, numeric_features, categorical_features = prepare_features(df)

    # 4. Train/test split
    print("\n" + "=" * 80)
    print("4. TRAIN/TEST SPLIT")
    print("=" * 80)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    # 5. Build pipeline
    print("\n" + "=" * 80)
    print("5. PIPELINE CREATION")
    print("=" * 80)
    pipeline = build_pipeline(numeric_features, categorical_features)

    # 6. Train model
    print("\n" + "=" * 80)
    print("6. MODEL TRAINING")
    print("=" * 80)
    print("Training Logistic Regression...")
    pipeline.fit(X_train, y_train)
    print("✓ Training complete")

    # 7. Evaluate
    print("\n" + "=" * 80)
    print("7. MODEL EVALUATION")
    print("=" * 80)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(y_test, y_pred, y_proba)

    print("\nTest Set Metrics:")
    print("-" * 40)
    for metric_name, value in metrics.items():
        print(f"  {metric_name.upper():<12}: {value:.4f}")

    # 8. Save artifacts
    print("\n" + "=" * 80)
    print("8. SAVING ARTIFACTS")
    print("=" * 80)

    # Save model
    joblib.dump(pipeline, model_path)
    print(f"✓ Model saved to: {model_path}")

    # Save metrics
    metadata = {
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'num_features': len(numeric_features) + len(categorical_features),
        'numeric_features': len(numeric_features),
        'categorical_features': len(categorical_features),
        'class_distribution': {
            'train': y_train.value_counts().to_dict(),
            'test': y_test.value_counts().to_dict()
        }
    }

    metrics_path = reports_dir / 'model_metrics.json'
    save_metrics(metrics, metadata, metrics_path)

    # Save plots
    plot_evaluation(y_test, y_pred, y_proba, reports_dir)

    # 9. Summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"\nModel: LogisticRegression")
    print(f"Test PR-AUC: {metrics['pr_auc']:.4f}")
    print(f"Test Recall: {metrics['recall']:.4f}")
    print(f"\nArtifacts saved:")
    print(f"  • Model: {model_path}")
    print(f"  • Metrics: {metrics_path}")
    print(f"  • Plots: {reports_dir / 'model_evaluation.png'}")
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
