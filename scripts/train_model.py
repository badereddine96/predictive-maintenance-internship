#!/usr/bin/env python3
"""
Train predictive maintenance model from processed data.

Improvements:
- XGBoost classifier (better than LogisticRegression for imbalanced data)
- Handles severe class imbalance (~2.7% faults) with scale_pos_weight
- Threshold optimization for better precision/recall tradeoff
- Enhanced evaluation with multiple threshold analysis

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
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)

# Try XGBoost first, fall back to RandomForest, then LogisticRegression
try:
    from xgboost import XGBClassifier
    MODEL_TYPE = 'XGBClassifier'
except ImportError:
    try:
        from sklearn.ensemble import RandomForestClassifier
        MODEL_TYPE = 'RandomForestClassifier'
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        MODEL_TYPE = 'LogisticRegression'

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


def validate_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that target variable exists and is properly formatted.

    NOTE: Target should already be created by extract_features.py.
    This function just validates it exists.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame (unchanged)

    Raises:
        ValueError: If target column is missing or invalid
    """
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found in data!\n"
            f"Expected: Target created by extract_features.py\n"
            f"Run: python scripts/extract_features.py"
        )

    # Validate target is binary
    unique_vals = df[TARGET_COL].dropna().unique()
    if not set(unique_vals).issubset({0, 1}):
        raise ValueError(f"Target must be binary (0/1), found: {unique_vals}")

    # Print class distribution
    counts = df[TARGET_COL].value_counts()
    print(f"\n✓ Target validated:")
    for cls, count in counts.items():
        pct = count / len(df) * 100
        print(f"  Class {cls}: {count:,} ({pct:.2f}%)")

    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Separate features and target, identify column types.

    ANTI-LEAKAGE: Only the target column is excluded.
    All other leakage columns should have been removed by extract_features.py.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (X, y, numeric_features, categorical_features)

    Raises:
        ValueError: If leakage columns are detected in features
    """
    # ONLY exclude target - all other leakage should be gone
    exclude_cols = [TARGET_COL]

    # SAFETY CHECK: Verify no leakage columns present
    leakage_keywords = ['FaultType', 'PassFail', 'DefectType', 'DefectCount', 'Resolution',
                        'Comments', 'Notes', 'PartsReplaced', 'Acknowledged']

    found_leakage = [col for col in df.columns if col in leakage_keywords]
    if found_leakage:
        raise ValueError(
            f"LEAKAGE DETECTED! Found leakage columns in processed data: {found_leakage}\n"
            f"These columns should have been removed by extract_features.py\n"
            f"Please re-run: python scripts/extract_features.py"
        )

    # Get feature columns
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

    # Additional safety check for suspicious column names
    suspicious = []
    for col in feature_cols:
        col_lower = col.lower()
        if any(word in col_lower for word in ['fault', 'fail', 'defect', 'resolution', 'replaced']):
            suspicious.append(col)

    if suspicious:
        print(f"\n  ⚠ WARNING: Suspicious column names detected:")
        for col in suspicious:
            print(f"    - {col}")
        print("  Please verify these are legitimate features and not leakage!")

    return X, y, numeric_features, categorical_features


def build_pipeline(numeric_features: list, categorical_features: list, scale_pos_weight: float) -> Pipeline:
    """
    Build preprocessing and model pipeline with XGBoost.

    Args:
        numeric_features: List of numeric column names
        categorical_features: List of categorical column names
        scale_pos_weight: Weight for positive class (handles imbalance)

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

    # Select best available classifier
    if MODEL_TYPE == 'XGBClassifier':
        from xgboost import XGBClassifier
        classifier = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False,
            n_jobs=1
        )
        print("\n✓ Pipeline created:")
        print(f"  Numeric: SimpleImputer(median) → StandardScaler")
        print(f"  Categorical: SimpleImputer(most_frequent) → OneHotEncoder")
        print(f"  Classifier: XGBoost (n_estimators=200, max_depth=6)")
        print(f"  Class imbalance: scale_pos_weight={scale_pos_weight:.2f}")

    elif MODEL_TYPE == 'RandomForestClassifier':
        from sklearn.ensemble import RandomForestClassifier
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=1
        )
        print("\n✓ Pipeline created:")
        print(f"  Numeric: SimpleImputer(median) → StandardScaler")
        print(f"  Categorical: SimpleImputer(most_frequent) → OneHotEncoder")
        print(f"  Classifier: RandomForest (n_estimators=100, balanced)")

    else:
        from sklearn.linear_model import LogisticRegression
        classifier = LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=1
        )
        print("\n✓ Pipeline created:")
        print(f"  Numeric: SimpleImputer(median) → StandardScaler")
        print(f"  Categorical: SimpleImputer(most_frequent) → OneHotEncoder")
        print(f"  Classifier: LogisticRegression (balanced)")

    # Full pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])

    return pipeline


def validate_no_train_test_leakage(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """
    CRITICAL: Validate no duplicate samples between train and test sets.

    This prevents train/test contamination that would inflate metrics.
    """
    # Convert to string representation for comparison
    train_hashes = set(X_train.apply(lambda row: hash(tuple(row)), axis=1))
    test_hashes = set(X_test.apply(lambda row: hash(tuple(row)), axis=1))

    overlap = train_hashes & test_hashes

    if len(overlap) > 0:
        raise ValueError(
            f"🚨 TRAIN/TEST LEAKAGE DETECTED! {len(overlap)} duplicate samples found between train and test sets.\n"
            f"This indicates the processed data contains duplicates that were not removed.\n"
            f"Please re-run: python scripts/extract_features.py"
        )

    print(f"  ✓ No train/test leakage: 0 duplicate samples between sets")


def train_test_split_data(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Perform stratified train/test split with strict validation.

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

    # CRITICAL: Validate no train/test contamination
    validate_no_train_test_leakage(X_train, X_test)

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


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    """
    Find optimal probability threshold using F1 score.

    Args:
        y_true: True labels
        y_proba: Prediction probabilities

    Returns:
        Dictionary with optimal threshold and associated metrics
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # Calculate F1 scores for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    # Find optimal threshold (maximize F1)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    # Get metrics at optimal threshold
    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)

    return {
        'threshold': float(optimal_threshold),
        'precision': float(precisions[optimal_idx]),
        'recall': float(recalls[optimal_idx]),
        'f1': float(f1_scores[optimal_idx]),
        'accuracy': float(accuracy_score(y_true, y_pred_optimal))
    }


def calculate_metrics_at_thresholds(y_true: np.ndarray, y_proba: np.ndarray,
                                    thresholds: list = [0.3, 0.4, 0.5]) -> dict:
    """
    Calculate metrics at multiple probability thresholds.

    Args:
        y_true: True labels
        y_proba: Prediction probabilities
        thresholds: List of thresholds to evaluate

    Returns:
        Dictionary mapping thresholds to metrics
    """
    threshold_metrics = {}

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        threshold_metrics[thresh] = {
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'accuracy': float(accuracy_score(y_true, y_pred))
        }

    return threshold_metrics


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """
    Calculate comprehensive classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels (at default 0.5 threshold)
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
        'model_type': MODEL_TYPE,
        'training_date': datetime.now().isoformat(),
        'random_state': RANDOM_STATE,
        'test_metrics': metrics,
        **metadata
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Metrics saved to: {output_path}")


def plot_evaluation(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray,
                    optimal_threshold_info: dict, output_dir: Path) -> None:
    """
    Generate and save enhanced evaluation plots.

    Args:
        y_true: True labels
        y_pred: Predicted labels (default threshold)
        y_proba: Prediction probabilities
        optimal_threshold_info: Dictionary with optimal threshold info
        output_dir: Directory to save plots
    """
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette('husl')

    # Create figure with 4 subplots
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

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

    # 2. Precision-Recall Curve with optimal threshold
    ax2 = fig.add_subplot(gs[0, 1])
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    baseline = y_true.sum() / len(y_true)

    ax2.plot(recall, precision, color='green', lw=2, label=f'PR (AP = {pr_auc:.4f})')
    ax2.axhline(y=baseline, color='navy', linestyle='--', label=f'Baseline ({baseline:.4f})')

    # Mark optimal threshold point
    opt_thresh = optimal_threshold_info['threshold']
    opt_prec = optimal_threshold_info['precision']
    opt_rec = optimal_threshold_info['recall']
    ax2.scatter([opt_rec], [opt_prec], color='red', s=100, zorder=5,
                label=f'Optimal (t={opt_thresh:.3f})')

    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall', fontsize=11)
    ax2.set_ylabel('Precision', fontsize=11)
    ax2.set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(alpha=0.3)

    # 3. Confusion Matrix (default threshold 0.5)
    ax3 = fig.add_subplot(gs[1, 0])
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Fault', 'Fault'])
    disp.plot(ax=ax3, cmap='Blues', values_format='d')
    ax3.set_title('Confusion Matrix (threshold=0.5)', fontsize=12, fontweight='bold')

    # 4. Threshold Analysis
    ax4 = fig.add_subplot(gs[1, 1])

    # Calculate metrics at various thresholds
    threshold_range = np.linspace(0.1, 0.9, 50)
    precisions_list = []
    recalls_list = []
    f1_scores_list = []

    for t in threshold_range:
        y_pred_t = (y_proba >= t).astype(int)
        precisions_list.append(precision_score(y_true, y_pred_t, zero_division=0))
        recalls_list.append(recall_score(y_true, y_pred_t, zero_division=0))
        f1_scores_list.append(f1_score(y_true, y_pred_t, zero_division=0))

    ax4.plot(threshold_range, precisions_list, 'b-', label='Precision', linewidth=2)
    ax4.plot(threshold_range, recalls_list, 'g-', label='Recall', linewidth=2)
    ax4.plot(threshold_range, f1_scores_list, 'r-', label='F1 Score', linewidth=2)

    # Mark optimal threshold
    ax4.axvline(x=opt_thresh, color='red', linestyle='--', linewidth=2,
                label=f'Optimal={opt_thresh:.3f}')

    ax4.set_xlabel('Probability Threshold', fontsize=11)
    ax4.set_ylabel('Score', fontsize=11)
    ax4.set_title('Threshold Analysis', fontsize=12, fontweight='bold')
    ax4.legend(loc='best')
    ax4.grid(alpha=0.3)
    ax4.set_xlim([0.1, 0.9])
    ax4.set_ylim([0.0, 1.0])

    plt.suptitle(f'Model Evaluation - {MODEL_TYPE}', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Save
    output_path = output_dir / 'model_evaluation.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Evaluation plots saved to: {output_path}")


def print_comparison_table(baseline_metrics: dict, new_metrics: dict) -> None:
    """
    Print comparison table of baseline vs new metrics.

    Args:
        baseline_metrics: Metrics from baseline model
        new_metrics: Metrics from improved model
    """
    print("\n" + "=" * 80)
    print("BASELINE vs IMPROVED MODEL COMPARISON")
    print("=" * 80)
    print(f"\n{'Metric':<15} {'Baseline':<12} {'Improved':<12} {'Change':<12}")
    print("-" * 55)

    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
        baseline_val = baseline_metrics.get(metric, 0)
        new_val = new_metrics.get(metric, 0)
        change = new_val - baseline_val
        change_pct = (change / baseline_val * 100) if baseline_val > 0 else 0

        sign = '+' if change >= 0 else ''
        print(f"{metric.upper():<15} {baseline_val:<12.4f} {new_val:<12.4f} "
              f"{sign}{change:.4f} ({sign}{change_pct:.1f}%)")

    print("=" * 80)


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
    print("PREDICTIVE MAINTENANCE MODEL TRAINING (IMPROVED)")
    print("=" * 80)
    print(f"Model: {MODEL_TYPE}")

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

    # Check for duplicates in processed data
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"⚠ WARNING: Found {dup_count:,} duplicate rows ({dup_count/len(df)*100:.1f}%)")
        print("  This may cause train/test leakage. Consider re-running feature extraction.")
    else:
        print(f"✓ No duplicates in processed data")

    # 2. Validate target
    print("\n" + "=" * 80)
    print("2. TARGET VALIDATION")
    print("=" * 80)
    df = validate_target(df)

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

    # 5. Calculate scale_pos_weight for imbalanced data
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / n_pos
    print(f"\n  Class imbalance ratio: {scale_pos_weight:.2f}:1 (negative:positive)")

    # 6. Build pipeline
    print("\n" + "=" * 80)
    print("5. PIPELINE CREATION")
    print("=" * 80)
    pipeline = build_pipeline(numeric_features, categorical_features, scale_pos_weight)

    # 7. Train model
    print("\n" + "=" * 80)
    print("6. MODEL TRAINING")
    print("=" * 80)
    print(f"Training {MODEL_TYPE}...")
    pipeline.fit(X_train, y_train)
    print("✓ Training complete")

    # 8. Evaluate
    print("\n" + "=" * 80)
    print("7. MODEL EVALUATION")
    print("=" * 80)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Default threshold (0.5) metrics
    metrics = calculate_metrics(y_test, y_pred, y_proba)

    print("\nTest Set Metrics (threshold=0.5):")
    print("-" * 40)
    for metric_name, value in metrics.items():
        print(f"  {metric_name.upper():<12}: {value:.4f}")

    # Find optimal threshold
    print("\n" + "=" * 80)
    print("8. THRESHOLD OPTIMIZATION")
    print("=" * 80)
    optimal_threshold_info = find_optimal_threshold(y_test, y_proba)

    print(f"\n✓ Optimal threshold: {optimal_threshold_info['threshold']:.4f} (maximizes F1)")
    print(f"  At optimal threshold:")
    print(f"    Precision: {optimal_threshold_info['precision']:.4f}")
    print(f"    Recall:    {optimal_threshold_info['recall']:.4f}")
    print(f"    F1 Score:  {optimal_threshold_info['f1']:.4f}")
    print(f"    Accuracy:  {optimal_threshold_info['accuracy']:.4f}")

    # Additional thresholds
    print(f"\n  Metrics at other thresholds:")
    threshold_metrics = calculate_metrics_at_thresholds(y_test, y_proba, [0.3, 0.4, 0.5])
    for thresh, thresh_metrics in sorted(threshold_metrics.items()):
        print(f"    t={thresh:.1f}: P={thresh_metrics['precision']:.3f}, "
              f"R={thresh_metrics['recall']:.3f}, F1={thresh_metrics['f1']:.3f}")

    # 9. Save artifacts
    print("\n" + "=" * 80)
    print("9. SAVING ARTIFACTS")
    print("=" * 80)

    # Save model
    joblib.dump(pipeline, model_path)
    print(f"✓ Model saved to: {model_path}")

    # Save metrics with threshold info
    metadata = {
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'num_features': len(numeric_features) + len(categorical_features),
        'numeric_features': len(numeric_features),
        'categorical_features': len(categorical_features),
        'class_distribution': {
            'train': y_train.value_counts().to_dict(),
            'test': y_test.value_counts().to_dict()
        },
        'scale_pos_weight': float(scale_pos_weight),
        'optimal_threshold': optimal_threshold_info,
        'threshold_analysis': threshold_metrics
    }

    metrics_path = reports_dir / 'model_metrics.json'
    save_metrics(metrics, metadata, metrics_path)

    # Save plots
    plot_evaluation(y_test, y_pred, y_proba, optimal_threshold_info, reports_dir)

    # 10. Load and compare with baseline
    baseline_path = reports_dir / 'model_metrics_baseline.json'
    if baseline_path.exists():
        with open(baseline_path, 'r') as f:
            baseline_data = json.load(f)
            baseline_metrics = baseline_data.get('test_metrics', {})

        print_comparison_table(baseline_metrics, metrics)

    # 11. Summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"\nModel: {MODEL_TYPE}")
    print(f"Test ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Test PR-AUC: {metrics['pr_auc']:.4f}")
    print(f"Test Recall: {metrics['recall']:.4f}")
    print(f"Optimal Threshold: {optimal_threshold_info['threshold']:.4f}")
    print(f"\nArtifacts saved:")
    print(f"  • Model: {model_path}")
    print(f"  • Metrics: {metrics_path}")
    print(f"  • Plots: {reports_dir / 'model_evaluation.png'}")
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
