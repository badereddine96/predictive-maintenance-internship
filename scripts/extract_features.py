#!/usr/bin/env python3
"""
FIXED: Feature extraction pipeline for predictive maintenance.

CRITICAL FIXES:
1. Deduplication of raw datasets BEFORE merging
2. Proper time-series merging (not vertical concat)
3. Fixed rolling window logic (no more 100% NaN)
4. Strict deduplication of final dataset
5. Proper time ordering for all operations

Usage:
    python scripts/extract_features.py
    python scripts/extract_features.py --sample 10000
"""

import sys
import gc
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from datetime import datetime

from utils_paths import get_paths, ensure_dirs

warnings.filterwarnings('ignore')

RANDOM_STATE = 42

# Leakage columns
LEAKAGE_COLUMNS = [
    'FaultType', 'PassFail', 'DefectType', 'DefectCount',
    'Resolution', 'Comments', 'Notes', 'PartsReplaced',
    'AcknowledgedBy', 'Acknowledged',
    'Date', 'AlertTimestamp', 'EventTimestamp', 'Timestamp', 'timestamp',
    'ScheduledDate', 'ActualDate', 'InspectionTime',
    'target',
]


def get_memory_usage_mb() -> float:
    """Get current process memory usage in MB."""
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except:
        return 0.0


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Optimize DataFrame memory usage."""
    # Downcast integers
    int_cols = df.select_dtypes(include=['int64']).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast='integer')

    # Downcast floats
    float_cols = df.select_dtypes(include=['float64']).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast='float')

    # Convert low-cardinality strings to category
    object_cols = df.select_dtypes(include=['object']).columns
    for col in object_cols:
        num_unique = df[col].nunique()
        num_total = len(df)
        if num_unique / num_total < 0.5:
            df[col] = df[col].astype('category')

    return df


def load_and_deduplicate_raw_data(raw_dir: Path, sample_size: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """
    Load all raw CSV files and DEDUPLICATE each one.

    CRITICAL FIX #1: Deduplication before merging prevents train/test leakage.
    """
    datasets = {}
    csv_files = sorted(raw_dir.glob('*.csv'))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    print(f"\nLoading and deduplicating {len(csv_files)} raw data files:")
    print(f"  Sample mode: {'Yes (' + str(sample_size) + ' rows/file)' if sample_size else 'No (full data)'}")

    total_rows_before = 0
    total_rows_after = 0

    for csv_path in csv_files:
        name = csv_path.stem

        # Load
        if sample_size:
            df = pd.read_csv(csv_path, nrows=sample_size)
        else:
            df = pd.read_csv(csv_path)

        rows_before = len(df)
        total_rows_before += rows_before

        # DEDUPLICATE
        df = df.drop_duplicates()
        rows_after = len(df)
        total_rows_after += rows_after

        duplicates_removed = rows_before - rows_after

        # Optimize memory
        df = optimize_dtypes(df)

        datasets[name] = df

        mem_mb = df.memory_usage(deep=True).sum() / 1024**2
        print(f"  ✓ {name}: {rows_after:,} rows (removed {duplicates_removed} dups) ({mem_mb:.1f} MB)")

    print(f"\n  Total: {total_rows_after:,} rows ({total_rows_before - total_rows_after:,} duplicates removed)")
    print(f"  Process memory: {get_memory_usage_mb():.1f} MB")

    return datasets


def parse_timestamps(datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Parse timestamp columns in each dataset.

    CRITICAL FIX #2: Proper time parsing for correct ordering.
    """
    print("\nParsing timestamps...")

    time_columns_map = {
        'sensor_telemetry': 'timestamp',
        'fault_stop_logs': 'EventTimestamp',
        'production_logs_hourly': 'Timestamp',
        'sensor_alerts': 'AlertTimestamp',
        'quality_control': 'InspectionTime',
        'environmental_conditions': 'Timestamp',
        'maintenance_schedule': 'ScheduledDate',
    }

    for name, df in datasets.items():
        if name in time_columns_map:
            time_col = time_columns_map[name]
            if time_col in df.columns:
                df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=[time_col])  # Remove rows with invalid timestamps
                print(f"  ✓ {name}: Parsed {time_col}")

    return datasets


def extract_target_from_faults(fault_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Extract target variable from fault logs.

    Creates a binary target (1=fault, 0=no fault) with proper time alignment.
    """
    if fault_logs is None or len(fault_logs) == 0:
        return pd.DataFrame()

    # Create fault indicator
    fault_logs = fault_logs.copy()
    fault_logs['target'] = 1  # All fault log entries are faults

    # Keep only: timestamp, machine_id, target
    if 'EventTimestamp' in fault_logs.columns:
        fault_logs = fault_logs.rename(columns={'EventTimestamp': 'timestamp'})
    if 'MachineID' in fault_logs.columns:
        fault_logs = fault_logs.rename(columns={'MachineID': 'machine_id'})

    # Standardize machine_id format
    if 'machine_id' in fault_logs.columns:
        fault_logs['machine_id'] = fault_logs['machine_id'].astype(str).str.upper().str.strip()

    result = fault_logs[['timestamp', 'machine_id', 'target']].copy()
    result = result.drop_duplicates()

    print(f"  Extracted {len(result):,} fault events")

    return result


def create_sensor_features_with_rolling(sensor_data: pd.DataFrame) -> pd.DataFrame:
    """
    Create rolling window features from sensor data.

    CRITICAL FIX #3: Proper rolling window computation to avoid 100% NaN.

    Key fixes:
    - Operates only on sensor_telemetry data (which has sensor columns)
    - Properly sorts by machine_id and timestamp BEFORE rolling
    - Uses groupby to compute per-machine rolling windows
    - Returns data with rolling features computed correctly
    """
    if sensor_data is None or len(sensor_data) == 0:
        return pd.DataFrame()

    print("\n  Creating rolling window features (FIXED)...")

    df = sensor_data.copy()

    # Standardize column names
    if 'timestamp' not in df.columns and 'Timestamp' in df.columns:
        df = df.rename(columns={'Timestamp': 'timestamp'})

    if 'machine_id' not in df.columns and 'MachineID' in df.columns:
        df = df.rename(columns={'MachineID': 'machine_id'})

    # Standardize machine_id format
    df['machine_id'] = df['machine_id'].astype(str).str.upper().str.strip()

    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])

    # CRITICAL: Sort by machine_id and timestamp BEFORE rolling
    df = df.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

    # Identify sensor columns (numeric columns that aren't IDs or timestamps)
    sensor_cols = []
    for col in df.columns:
        if col in ['machine_id', 'timestamp', 'target']:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            sensor_cols.append(col)

    print(f"    Found {len(sensor_cols)} sensor columns: {sensor_cols[:5]}")

    # Create rolling features for each sensor
    windows = [3, 5, 10]
    features_added = 0

    for sensor in sensor_cols:
        for window in windows:
            try:
                # Rolling mean - FIXED: proper groupby application
                col_mean = f'{sensor}_rolling_mean_{window}'
                df[col_mean] = (
                    df.groupby('machine_id')[sensor]
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(0, drop=True)  # Drop machine_id from index
                )
                df[col_mean] = df[col_mean].astype(np.float32)

                # Rolling std
                col_std = f'{sensor}_rolling_std_{window}'
                df[col_std] = (
                    df.groupby('machine_id')[sensor]
                    .rolling(window=window, min_periods=1)
                    .std()
                    .reset_index(0, drop=True)
                )
                df[col_std] = df[col_std].astype(np.float32)

                features_added += 2

            except Exception as e:
                print(f"    ⚠ Error creating rolling features for {sensor}: {e}")

    print(f"    ✓ Added {features_added} rolling features")

    # Verify no 100% NaN columns
    rolling_cols = [c for c in df.columns if 'rolling' in c]
    if rolling_cols:
        sample_col = rolling_cols[0]
        missing_pct = df[sample_col].isna().sum() / len(df) * 100
        print(f"    Validation: {sample_col} has {missing_pct:.1f}% missing (should be < 5%)")

    return df


def merge_time_series_data(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge time-series datasets properly using time-based joins.

    CRITICAL FIX #4: Proper time-series merging instead of vertical concat.

    Strategy:
    1. Start with sensor_telemetry (main time series with features)
    2. Add rolling features to sensors
    3. Merge with fault logs to create target
    4. Keep all sensor observations (left join style)
    5. Fill target with 0 where no fault occurred
    """
    print("\n  Merging time-series datasets (FIXED LOGIC)...")

    # 1. Start with sensor telemetry (has the time series and sensor readings)
    if 'sensor_telemetry' not in datasets:
        raise ValueError("sensor_telemetry dataset is required but not found")

    main_df = datasets['sensor_telemetry'].copy()
    print(f"    Base: sensor_telemetry with {len(main_df):,} rows")

    # 2. Create rolling features on sensor data
    main_df = create_sensor_features_with_rolling(main_df)

    # 3. Extract target from fault logs using time-window approach
    if 'fault_stop_logs' in datasets:
        fault_targets = extract_target_from_faults(datasets['fault_stop_logs'])

        if len(fault_targets) > 0:
            # For predictive maintenance: mark sensor readings within 24h before a fault as "fault"
            # This creates a realistic supervised learning problem
            main_df['target'] = 0

            for _, fault_row in fault_targets.iterrows():
                fault_time = fault_row['timestamp']
                fault_machine = fault_row['machine_id']

                # Mark sensor readings from this machine within 24 hours before fault
                time_window = pd.Timedelta(hours=24)
                mask = (
                    (main_df['machine_id'] == fault_machine) &
                    (main_df['timestamp'] <= fault_time) &
                    (main_df['timestamp'] > fault_time - time_window)
                )
                main_df.loc[mask, 'target'] = 1

            main_df['target'] = main_df['target'].astype(np.int8)
            print(f"    Merged fault targets: {main_df['target'].sum():,} sensor readings marked as pre-fault")
        else:
            main_df['target'] = 0
    else:
        main_df['target'] = 0

    # 4. Add environmental conditions if available (global data, timestamp only)
    if 'environmental_conditions' in datasets:
        env_df = datasets['environmental_conditions'].copy()
        if 'Timestamp' in env_df.columns:
            env_df = env_df.rename(columns={'Timestamp': 'timestamp'})
        if 'MachineID' in env_df.columns:
            env_df = env_df.rename(columns={'MachineID': 'machine_id'})

        # Merge environmental data - only on timestamp if no machine_id
        if 'machine_id' in env_df.columns:
            env_df['machine_id'] = env_df['machine_id'].astype(str).str.upper().str.strip()
            main_df = main_df.merge(
                env_df,
                on=['machine_id', 'timestamp'],
                how='left',
                suffixes=('', '_env')
            )
        else:
            # Global environmental data - merge on timestamp only
            main_df = main_df.merge(
                env_df,
                on='timestamp',
                how='left',
                suffixes=('', '_env')
            )
        print(f"    Merged environmental_conditions")

    # 5. Add machine metadata (time-invariant, join on machine_id only)
    if 'machine_metadata' in datasets:
        machine_df = datasets['machine_metadata'].copy()
        if 'MachineID' in machine_df.columns:
            machine_df = machine_df.rename(columns={'MachineID': 'machine_id'})
        machine_df['machine_id'] = machine_df['machine_id'].astype(str).str.upper().str.strip()

        # Drop timestamp-related columns from machine metadata
        time_cols_to_drop = [c for c in machine_df.columns if 'Date' in c or 'Time' in c or 'timestamp' in c.lower()]
        machine_df = machine_df.drop(columns=time_cols_to_drop, errors='ignore')

        main_df = main_df.merge(
            machine_df,
            on='machine_id',
            how='left',
            suffixes=('', '_machine')
        )
        print(f"    Merged machine_metadata")

    print(f"    Final merged dataset: {len(main_df):,} rows × {len(main_df.columns)} columns")

    return main_df


def remove_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove all leakage columns."""
    leakage_found = [col for col in LEAKAGE_COLUMNS if col in df.columns and col != 'target']

    if leakage_found:
        print(f"\n  Removing {len(leakage_found)} leakage columns:")
        for col in leakage_found[:10]:
            print(f"    - {col}")
        if len(leakage_found) > 10:
            print(f"    ... and {len(leakage_found) - 10} more")

        df = df.drop(columns=leakage_found)

    return df


def final_deduplication(df: pd.DataFrame) -> pd.DataFrame:
    """
    Final deduplication of merged dataset.

    CRITICAL FIX #5: Ensure no duplicates in final dataset.
    """
    print("\n  Final deduplication...")

    rows_before = len(df)
    df = df.drop_duplicates()
    rows_after = len(df)

    duplicates_removed = rows_before - rows_after

    print(f"    Removed {duplicates_removed:,} duplicate rows ({duplicates_removed/rows_before*100:.1f}%)")
    print(f"    Final dataset: {rows_after:,} rows")

    return df


def clean_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names."""
    new_cols = {}
    for col in df.columns:
        new_col = col.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
        new_col = new_col.replace('-', '_').replace('%', 'pct').replace('.', '_')
        new_col = new_col.replace('__', '_').strip('_')
        new_cols[col] = new_col

    df = df.rename(columns=new_cols)
    return df


def extract_features(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Main feature extraction with all critical fixes.
    """
    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION (FULLY FIXED)")
    print("=" * 80)

    # Parse timestamps
    datasets = parse_timestamps(datasets)

    # Merge time series properly
    print("\n1. Time-series merging...")
    df = merge_time_series_data(datasets)

    # Remove leakage columns
    print("\n2. Removing leakage columns...")
    df = remove_leakage_columns(df)

    # Final deduplication
    print("\n3. Final deduplication...")
    df = final_deduplication(df)

    # Clean feature names
    print("\n4. Cleaning feature names...")
    df = clean_feature_names(df)

    # Optimize memory
    print("\n5. Memory optimization...")
    df = optimize_dtypes(df)

    # Validation
    print("\n6. Validation...")
    print(f"  Total samples: {len(df):,}")
    print(f"  Total features: {len(df.columns) - 1}")

    if 'target' in df.columns:
        target_counts = df['target'].value_counts()
        print(f"  Target distribution:")
        for cls, count in target_counts.items():
            print(f"    Class {cls}: {count:,} ({count/len(df)*100:.2f}%)")

    # Check rolling features
    rolling_cols = [c for c in df.columns if 'rolling' in c]
    if rolling_cols:
        print(f"  Rolling features: {len(rolling_cols)}")
        sample_col = rolling_cols[0]
        missing_pct = df[sample_col].isna().sum() / len(df) * 100
        if missing_pct > 50:
            print(f"    ⚠ WARNING: {sample_col} has {missing_pct:.1f}% missing!")
        else:
            print(f"    ✓ {sample_col} has {missing_pct:.1f}% missing (OK)")

    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"  ⚠ WARNING: {dup_count} duplicates still present!")
    else:
        print(f"  ✓ No duplicates in final dataset")

    print(f"  Process memory: {get_memory_usage_mb():.1f} MB")

    return df


def save_processed_data(df: pd.DataFrame, output_dir: Path) -> None:
    """Save processed data."""
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / 'model_input.parquet'
    df.to_parquet(output_path, index=False, engine='pyarrow', compression='snappy')

    file_size_mb = output_path.stat().st_size / 1024 / 1024

    print(f"\n✓ Processed data saved to: {output_path}")
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  File size: {file_size_mb:.2f} MB")


def main():
    """Main execution pipeline."""
    parser = argparse.ArgumentParser(description='Extract features (FIXED VERSION)')
    parser.add_argument('--raw', type=str, default='data/raw')
    parser.add_argument('--out', type=str, default='data/processed')
    parser.add_argument('--sample', type=int, default=None)
    args = parser.parse_args()

    print("=" * 80)
    print("PREDICTIVE MAINTENANCE - FEATURE EXTRACTION (FIXED)")
    print("=" * 80)
    print(f"Mode: {'SAMPLE (' + str(args.sample) + ' rows/file)' if args.sample else 'FULL DATA'}")

    paths = get_paths()
    root = paths['ROOT']

    raw_dir = root / args.raw if not Path(args.raw).is_absolute() else Path(args.raw)
    out_dir = root / args.out if not Path(args.out).is_absolute() else Path(args.out)

    ensure_dirs([out_dir])

    # Load and deduplicate
    print("\n" + "=" * 80)
    print("LOADING RAW DATA")
    print("=" * 80)
    datasets = load_and_deduplicate_raw_data(raw_dir, sample_size=args.sample)

    # Extract features
    df = extract_features(datasets)

    # Clean up
    del datasets
    gc.collect()

    # Save
    print("\n" + "=" * 80)
    print("SAVING PROCESSED DATA")
    print("=" * 80)
    save_processed_data(df, out_dir)

    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 80)
    print("\n✓ Ready for model training!")
    print(f"  Next step: python scripts/train_model.py")

    if args.sample:
        print(f"\n⚠ Note: You ran in SAMPLE mode ({args.sample} rows/file)")
        print("  For production training, re-run without --sample flag")


if __name__ == '__main__':
    main()
