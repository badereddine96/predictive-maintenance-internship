#!/usr/bin/env python3
"""
Prediction module for predictive maintenance model.

Provides functions to load model and make predictions on new data.

Usage:
    # Single prediction from JSON
    python -m src.predict --json examples/sample.json

    # Batch predictions from CSV
    python -m src.predict --csv examples/batch.csv --out reports/batch_predictions.csv

    # Programmatic usage
    from src.predict import load_model, predict_one, predict_batch

    model = load_model()
    result = predict_one({"PartName": "Adhesive Glue", ...})
    df_results = predict_batch("data.csv")
"""

import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, Union, List, Any

import numpy as np
import pandas as pd
import joblib

# Try to import utils_paths
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
    from utils_paths import get_paths
    PATHS_AVAILABLE = True
except ImportError:
    PATHS_AVAILABLE = False

warnings.filterwarnings('ignore')


# Feature names (must match training script)
# IMPORTANT: Only 'target' should be excluded
# All other leakage columns are removed during feature extraction
EXCLUDED_FEATURES = [
    'target'
]

# Legacy columns that should NOT be in processed data
# (These are removed by extract_features.py, but listed here for reference)
LEAKAGE_COLUMNS_REMOVED = [
    'FaultType', 'PassFail', 'DefectType', 'DefectCount', 'Resolution',
    'Comments', 'Notes', 'PartsReplaced', 'Acknowledged', 'AcknowledgedBy',
    'Date', 'AlertTimestamp', 'EventTimestamp', 'Timestamp', 'timestamp',
    'ScheduledDate', 'ActualDate', 'InspectionTime'
]


def get_project_root() -> Path:
    """
    Get project root directory.

    Returns:
        Path to project root
    """
    if PATHS_AVAILABLE:
        paths = get_paths()
        return paths['ROOT']
    else:
        # Fallback: assume this file is in src/, go up one level
        return Path(__file__).resolve().parent.parent


def load_model(path: Union[str, Path] = "models/best_model.joblib") -> Any:
    """
    Load trained model pipeline.

    Args:
        path: Path to model file (relative to project root or absolute)

    Returns:
        Loaded sklearn pipeline

    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    path = Path(path)

    # If relative path, make it relative to project root
    if not path.is_absolute():
        root = get_project_root()
        path = root / path

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at: {path}\n"
            f"Train a model first: python scripts/train_model.py"
        )

    try:
        model = joblib.load(path)
        print(f"✓ Model loaded from: {path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def required_features() -> List[str]:
    """
    Get ordered list of feature names expected by the model.

    Returns:
        List of feature column names
    """
    # Load a sample to get all columns
    root = get_project_root()
    data_path = root / 'data' / 'processed' / 'model_input.parquet'

    if not data_path.exists():
        data_path = root / 'data' / 'processed' / 'model_input.csv'

    if not data_path.exists():
        raise FileNotFoundError(
            "Cannot determine required features: no model_input file found.\n"
            "Expected: data/processed/model_input.parquet or .csv"
        )

    # Load and get feature columns
    if data_path.suffix == '.parquet':
        try:
            # Try with nrows parameter (newer pandas/pyarrow)
            df = pd.read_parquet(data_path, nrows=1)
        except TypeError:
            # Fallback: load full file and take first row
            df = pd.read_parquet(data_path)
            df = df.head(1)
    else:
        df = pd.read_csv(data_path, nrows=1)

    features = [col for col in df.columns if col not in EXCLUDED_FEATURES]
    return features


def validate_features(data: pd.DataFrame, required: List[str]) -> pd.DataFrame:
    """
    Validate and align input data with required features.

    Args:
        data: Input DataFrame
        required: List of required feature names

    Returns:
        DataFrame with all required features (adds missing columns with NaN)

    Raises:
        ValueError: If validation fails critically
    """
    # Get missing columns
    missing_cols = set(required) - set(data.columns)
    extra_cols = set(data.columns) - set(required) - set(EXCLUDED_FEATURES)

    # Info about column differences
    if missing_cols:
        print(f"⚠ Adding {len(missing_cols)} missing columns with NaN (will be imputed)")
        if len(missing_cols) <= 10:
            print(f"  Missing: {list(missing_cols)[:10]}")

    if extra_cols and len(extra_cols) <= 10:
        print(f"ℹ Ignoring {len(extra_cols)} extra columns: {list(extra_cols)[:10]}")

    # Add missing columns with NaN
    for col in missing_cols:
        data[col] = np.nan

    # Reorder to match required features
    data = data[required]

    return data


def predict_one(sample: Dict[str, Any], model_path: str = "models/best_model.joblib") -> Dict[str, Any]:
    """
    Make prediction for a single sample.

    Args:
        sample: Dictionary with feature values
        model_path: Path to model file

    Returns:
        Dictionary with keys:
            - prediction: Predicted class (0 or 1)
            - probability: Probability of positive class (fault)
            - class_label: Human-readable class name

    Example:
        >>> result = predict_one({"PartName": "Adhesive Glue", "Quantity": 82.0, ...})
        >>> print(result)
        {'prediction': 0, 'probability': 0.023, 'class_label': 'No Fault'}
    """
    # Load model
    model = load_model(model_path)

    # Get required features
    features = required_features()

    # Convert sample to DataFrame
    df = pd.DataFrame([sample])

    # Validate and align features
    df = validate_features(df, features)

    # Make prediction
    try:
        prediction = model.predict(df)[0]

        # Get probability if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df)[0]
            # Positive class probability (class 1)
            probability = float(proba[1]) if len(proba) > 1 else float(proba[0])
        else:
            # Fallback: use decision function or just the prediction
            if hasattr(model, 'decision_function'):
                score = model.decision_function(df)[0]
                # Convert to probability-like score
                probability = float(1 / (1 + np.exp(-score)))
            else:
                probability = float(prediction)

        # Create result
        result = {
            'prediction': int(prediction),
            'probability': probability,
            'class_label': 'Fault' if prediction == 1 else 'No Fault'
        }

        return result

    except Exception as e:
        raise RuntimeError(f"Prediction failed: {e}")


def predict_batch(
    df_or_path: Union[pd.DataFrame, str, Path],
    model_path: str = "models/best_model.joblib"
) -> pd.DataFrame:
    """
    Make predictions for multiple samples.

    Args:
        df_or_path: DataFrame or path to CSV file
        model_path: Path to model file

    Returns:
        DataFrame with original data plus prediction columns:
            - prediction: Predicted class (0 or 1)
            - probability: Probability of positive class
            - class_label: Human-readable class name

    Example:
        >>> df_results = predict_batch("examples/batch.csv")
        >>> print(df_results[['prediction', 'probability', 'class_label']])
    """
    # Load model
    model = load_model(model_path)

    # Load data
    if isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
        print(f"✓ Using provided DataFrame: {len(df)} rows")
    else:
        path = Path(df_or_path)
        if not path.is_absolute():
            root = get_project_root()
            path = root / path

        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        if path.suffix == '.csv':
            df = pd.read_csv(path)
        elif path.suffix == '.parquet':
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix} (use .csv or .parquet)")

        print(f"✓ Loaded data from: {path} ({len(df)} rows)")

    # Get required features
    features = required_features()

    # Validate and align features
    df_features = validate_features(df.copy(), features)

    # Make predictions
    try:
        predictions = model.predict(df_features)
        df['prediction'] = predictions

        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            probas = model.predict_proba(df_features)
            # Positive class probability (class 1)
            df['probability'] = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]
        else:
            # Fallback
            if hasattr(model, 'decision_function'):
                scores = model.decision_function(df_features)
                df['probability'] = 1 / (1 + np.exp(-scores))
            else:
                df['probability'] = predictions.astype(float)

        # Add class labels
        df['class_label'] = df['prediction'].map({0: 'No Fault', 1: 'Fault'})

        print(f"✓ Predictions complete: {len(df)} rows")
        print(f"  Predicted Faults: {(df['prediction'] == 1).sum()}")
        print(f"  Predicted No Fault: {(df['prediction'] == 0).sum()}")

        return df

    except Exception as e:
        raise RuntimeError(f"Batch prediction failed: {e}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Make predictions using trained predictive maintenance model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single prediction from JSON
  python -m src.predict --json examples/sample.json

  # Batch predictions from CSV
  python -m src.predict --csv examples/batch.csv --out reports/batch_predictions.csv

  # Use custom model
  python -m src.predict --csv data.csv --model custom_model.joblib --out results.csv
        """
    )

    parser.add_argument('--json', type=str, help='Path to JSON file with single sample')
    parser.add_argument('--csv', type=str, help='Path to CSV file with batch samples')
    parser.add_argument('--model', type=str, default='models/best_model.joblib',
                        help='Path to model file (default: models/best_model.joblib)')
    parser.add_argument('--out', type=str, help='Output path for batch predictions (CSV)')

    args = parser.parse_args()

    # Validate arguments
    if not args.json and not args.csv:
        parser.error("Provide either --json or --csv input file")

    if args.json and args.csv:
        parser.error("Provide only one of --json or --csv, not both")

    print("=" * 80)
    print("PREDICTIVE MAINTENANCE - INFERENCE")
    print("=" * 80)

    try:
        # Single prediction from JSON
        if args.json:
            print(f"\nLoading sample from: {args.json}")

            json_path = Path(args.json)
            if not json_path.is_absolute():
                json_path = get_project_root() / json_path

            if not json_path.exists():
                print(f"✗ Error: File not found: {json_path}")
                sys.exit(1)

            with open(json_path, 'r') as f:
                sample = json.load(f)

            print(f"✓ Loaded sample with {len(sample)} features")

            # Predict
            result = predict_one(sample, model_path=args.model)

            # Print result
            print("\n" + "=" * 80)
            print("PREDICTION RESULT")
            print("=" * 80)
            print(f"  Prediction:  {result['prediction']} ({result['class_label']})")
            print(f"  Probability: {result['probability']:.4f}")
            print("=" * 80)

        # Batch prediction from CSV
        elif args.csv:
            # Predict
            df_results = predict_batch(args.csv, model_path=args.model)

            # Save if output path provided
            if args.out:
                out_path = Path(args.out)
                if not out_path.is_absolute():
                    out_path = get_project_root() / out_path

                # Ensure output directory exists
                out_path.parent.mkdir(parents=True, exist_ok=True)

                df_results.to_csv(out_path, index=False)
                print(f"\n✓ Results saved to: {out_path}")
            else:
                # Print summary
                print("\n" + "=" * 80)
                print("PREDICTION SUMMARY")
                print("=" * 80)
                print(df_results[['prediction', 'probability', 'class_label']].head(10))
                if len(df_results) > 10:
                    print(f"\n... and {len(df_results) - 10} more rows")
                print("=" * 80)
                print("\nℹ Use --out to save full results to CSV")

        print("\n✓ Inference complete")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
