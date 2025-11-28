#!/usr/bin/env python3
"""
Comprehensive data validation test suite.

Tests:
1. Duplicate row detection
2. Missing value analysis
3. Label leakage detection
4. Shuffled label test
5. Train/test duplication check
6. Feature-target correlation
7. Data quality checks

Usage:
    pytest tests/test_data_validation.py -v
    python tests/test_data_validation.py
"""

import sys
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DATA_PATH = PROJECT_ROOT / 'data' / 'processed' / 'model_input.parquet'
RANDOM_STATE = 42

LEAKAGE_COLUMNS = [
    'FaultType', 'PassFail', 'DefectType', 'DefectCount',
    'Resolution', 'Comments', 'Notes', 'PartsReplaced',
    'Acknowledged', 'AcknowledgedBy'
]

SUSPICIOUS_KEYWORDS = [
    'fault', 'fail', 'defect', 'resolution', 'replaced', 'repair'
]

# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def processed_data():
    """Load processed data for testing."""
    if not PROCESSED_DATA_PATH.exists():
        pytest.skip(f"Processed data not found: {PROCESSED_DATA_PATH}")

    df = pd.read_parquet(PROCESSED_DATA_PATH)
    return df


@pytest.fixture(scope="module")
def train_test_data(processed_data):
    """Create train/test split for testing."""
    if 'target' not in processed_data.columns:
        pytest.skip("Target column not found in processed data")

    X = processed_data.drop(columns=['target'])
    y = processed_data['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# ============================================================================
# TEST 1: DUPLICATE ROW DETECTION
# ============================================================================

def test_no_duplicate_rows(processed_data):
    """Test that processed data contains no duplicate rows."""
    duplicates = processed_data.duplicated().sum()

    print(f"\n  Duplicate rows found: {duplicates}")

    assert duplicates == 0, \
        f"Found {duplicates} duplicate rows in processed data ({duplicates/len(processed_data)*100:.2f}%)"


# ============================================================================
# TEST 2: MISSING VALUE ANALYSIS
# ============================================================================

def test_missing_values_reasonable(processed_data):
    """Test that missing values are within acceptable limits."""
    missing_pct = (processed_data.isnull().sum() / len(processed_data) * 100)

    # Rolling features may have some missing values at the start
    rolling_cols = [c for c in processed_data.columns if 'rolling' in c]

    critical_failures = []
    for col, pct in missing_pct.items():
        # Rolling features can have up to 10% missing (first few rows)
        if col in rolling_cols:
            if pct > 10:
                critical_failures.append(f"{col}: {pct:.1f}% missing (>10%)")
        # Non-rolling features should have <50% missing
        elif pct > 50 and col != 'target':
            critical_failures.append(f"{col}: {pct:.1f}% missing (>50%)")

    print(f"\n  Features with >50% missing: {len(critical_failures)}")
    if critical_failures:
        print(f"  Critical issues:")
        for issue in critical_failures[:5]:
            print(f"    - {issue}")

    # Rolling features specifically
    rolling_missing = {c: missing_pct[c] for c in rolling_cols if c in missing_pct.index}
    max_rolling_missing = max(rolling_missing.values()) if rolling_missing else 0

    print(f"  Max rolling feature missing: {max_rolling_missing:.1f}%")

    assert max_rolling_missing < 10, \
        f"Rolling features have {max_rolling_missing:.1f}% missing (should be <10%)"


# ============================================================================
# TEST 3: LABEL LEAKAGE DETECTION
# ============================================================================

def test_no_leakage_columns(processed_data):
    """Test that known leakage columns are not present."""
    found_leakage = [col for col in LEAKAGE_COLUMNS if col in processed_data.columns and col != 'target']

    print(f"\n  Leakage columns found: {len(found_leakage)}")
    if found_leakage:
        print(f"  Columns: {found_leakage}")

    assert len(found_leakage) == 0, \
        f"Found leakage columns in processed data: {found_leakage}"


def test_no_suspicious_column_names(processed_data):
    """Test that column names don't contain suspicious keywords."""
    suspicious = []
    for col in processed_data.columns:
        if col == 'target':
            continue
        col_lower = col.lower()
        for keyword in SUSPICIOUS_KEYWORDS:
            if keyword in col_lower:
                suspicious.append(col)
                break

    print(f"\n  Suspicious columns found: {len(suspicious)}")
    if suspicious:
        print(f"  Columns: {suspicious[:5]}")

    # Warning only (not a hard failure)
    if len(suspicious) > 0:
        warnings.warn(f"Found {len(suspicious)} suspicious column names: {suspicious[:3]}")


# ============================================================================
# TEST 4: SHUFFLED LABEL TEST
# ============================================================================

def test_shuffled_label_performance(train_test_data):
    """
    Test model performance on shuffled labels.
    If accuracy > 60% on shuffled labels, there's likely leakage.
    """
    X_train, X_test, y_train, y_test = train_test_data

    # Use only numeric features for speed
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    X_train_numeric = X_train[numeric_cols]
    X_test_numeric = X_test[numeric_cols]

    # Shuffle labels randomly
    y_train_shuffled = y_train.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # Build simple pipeline
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])

    # Train on shuffled labels
    pipeline.fit(X_train_numeric, y_train_shuffled)

    # Evaluate on real labels
    y_pred = pipeline.predict(X_test_numeric)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n  Shuffled label test accuracy: {accuracy:.4f}")
    print(f"  Expected: ~0.50 (random guessing)")
    print(f"  Threshold: <0.60 (pass), >=0.60 (fail)")

    assert accuracy < 0.60, \
        f"Model achieves {accuracy:.2%} accuracy on shuffled labels (expected ~50%). " \
        f"This indicates label leakage!"


# ============================================================================
# TEST 5: TRAIN/TEST DUPLICATION CHECK
# ============================================================================

def test_no_train_test_duplication(train_test_data):
    """Test that train and test sets have no duplicate samples."""
    X_train, X_test, y_train, y_test = train_test_data

    # Convert to hashes for comparison
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test, index=False))

    overlap = train_hashes & test_hashes

    print(f"\n  Train set size: {len(X_train):,}")
    print(f"  Test set size: {len(X_test):,}")
    print(f"  Duplicate samples: {len(overlap)}")

    assert len(overlap) == 0, \
        f"Found {len(overlap)} duplicate samples between train and test sets. " \
        f"This invalidates model performance metrics!"


# ============================================================================
# TEST 6: FEATURE-TARGET CORRELATION
# ============================================================================

def test_feature_target_correlation(processed_data):
    """Test that no features have suspiciously high correlation with target."""
    if 'target' not in processed_data.columns:
        pytest.skip("Target column not found")

    numeric_features = processed_data.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f != 'target']

    high_corr_features = []
    for feature in numeric_features:
        corr = processed_data[feature].corr(processed_data['target'])
        if not np.isnan(corr) and abs(corr) > 0.9:
            high_corr_features.append((feature, abs(corr)))

    print(f"\n  Features with |correlation| > 0.9: {len(high_corr_features)}")
    if high_corr_features:
        print(f"  High correlation features:")
        for feat, corr in high_corr_features[:5]:
            print(f"    - {feat}: {corr:.4f}")

    assert len(high_corr_features) == 0, \
        f"Found {len(high_corr_features)} features with correlation > 0.9: " \
        f"{[f[0] for f in high_corr_features]}"


# ============================================================================
# TEST 7: DATA QUALITY CHECKS
# ============================================================================

def test_target_distribution(processed_data):
    """Test that target distribution is reasonable."""
    if 'target' not in processed_data.columns:
        pytest.skip("Target column not found")

    target_counts = processed_data['target'].value_counts()
    total = len(processed_data)

    class_0 = target_counts.get(0, 0)
    class_1 = target_counts.get(1, 0)

    print(f"\n  Class 0 (No Fault): {class_0:,} ({class_0/total*100:.2f}%)")
    print(f"  Class 1 (Fault): {class_1:,} ({class_1/total*100:.2f}%)")

    # Check that both classes exist
    assert class_0 > 0 and class_1 > 0, \
        "Target must have both classes (0 and 1)"

    # Check that minority class is at least 1%
    minority_pct = min(class_0, class_1) / total * 100
    assert minority_pct >= 1.0, \
        f"Minority class is only {minority_pct:.2f}% (should be >= 1%)"


def test_no_constant_features(processed_data):
    """Test that no features are constant (all same value)."""
    constant_features = []
    for col in processed_data.columns:
        if col != 'target':
            if processed_data[col].nunique() == 1:
                constant_features.append(col)

    print(f"\n  Constant features: {len(constant_features)}")
    if constant_features:
        print(f"  Features: {constant_features[:5]}")

    assert len(constant_features) == 0, \
        f"Found {len(constant_features)} constant features: {constant_features}"


def test_feature_count(processed_data):
    """Test that dataset has expected number of features."""
    num_features = len(processed_data.columns) - 1  # Exclude target

    print(f"\n  Number of features: {num_features}")
    print(f"  Expected: ~46 (41 numeric + 5 categorical)")

    # Reasonable range: 40-50 features
    assert 40 <= num_features <= 50, \
        f"Unexpected number of features: {num_features} (expected 40-50)"


def test_sample_count(processed_data):
    """Test that dataset has reasonable number of samples."""
    num_samples = len(processed_data)

    print(f"\n  Number of samples: {num_samples:,}")
    print(f"  Expected: >100,000")

    assert num_samples > 100000, \
        f"Dataset too small: {num_samples:,} samples (expected >100k)"


# ============================================================================
# TEST 8: ROLLING FEATURES VALIDATION
# ============================================================================

def test_rolling_features_computed(processed_data):
    """Test that rolling features were computed correctly."""
    rolling_cols = [c for c in processed_data.columns if 'rolling' in c]

    print(f"\n  Rolling features found: {len(rolling_cols)}")
    print(f"  Expected: ~30 (5 sensors × 2 stats × 3 windows)")

    assert len(rolling_cols) >= 25, \
        f"Too few rolling features: {len(rolling_cols)} (expected ~30)"

    # Check that rolling features are not 100% NaN
    for col in rolling_cols[:5]:  # Check first 5
        missing_pct = processed_data[col].isna().sum() / len(processed_data) * 100
        assert missing_pct < 50, \
            f"Rolling feature {col} has {missing_pct:.1f}% missing (should be <50%)"


# ============================================================================
# MAIN (for standalone execution)
# ============================================================================

if __name__ == '__main__':
    # Run tests manually
    print("=" * 80)
    print("RUNNING DATA VALIDATION TESTS")
    print("=" * 80)

    # Load data
    if not PROCESSED_DATA_PATH.exists():
        print(f"\nERROR: Processed data not found: {PROCESSED_DATA_PATH}")
        print("Run: python scripts/extract_features.py")
        sys.exit(1)

    df = pd.read_parquet(PROCESSED_DATA_PATH)
    print(f"\nLoaded data: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Create train/test split
    X = df.drop(columns=['target'])
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    train_test = (X_train, X_test, y_train, y_test)

    # Run tests
    tests = [
        ("Duplicate Rows", lambda: test_no_duplicate_rows(df)),
        ("Missing Values", lambda: test_missing_values_reasonable(df)),
        ("Leakage Columns", lambda: test_no_leakage_columns(df)),
        ("Suspicious Names", lambda: test_no_suspicious_column_names(df)),
        ("Shuffled Labels", lambda: test_shuffled_label_performance(train_test)),
        ("Train/Test Duplication", lambda: test_no_train_test_duplication(train_test)),
        ("Feature Correlation", lambda: test_feature_target_correlation(df)),
        ("Target Distribution", lambda: test_target_distribution(df)),
        ("Constant Features", lambda: test_no_constant_features(df)),
        ("Feature Count", lambda: test_feature_count(df)),
        ("Sample Count", lambda: test_sample_count(df)),
        ("Rolling Features", lambda: test_rolling_features_computed(df))
    ]

    passed = 0
    failed = 0

    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 80)
        try:
            test_func()
            print(f"✅ PASSED")
            passed += 1
        except AssertionError as e:
            print(f"❌ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"⚠️  ERROR: {e}")
            failed += 1

    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    print(f"Total Tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed == 0:
        print("\n✅ All validation tests passed!")
        sys.exit(0)
    else:
        print(f"\n❌ {failed} test(s) failed. Please review and fix issues.")
        sys.exit(1)
