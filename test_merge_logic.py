#!/usr/bin/env python
"""
Test script to verify the robust merge logic works correctly.
This can be run standalone to test before integrating into the notebook.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# Change to project directory
os.chdir('/home/bader/predictive-maintenance-project')
print(f"Working directory: {os.getcwd()}\n")

# Try to import pyarrow and auto-install if missing
try:
    import pyarrow
    print(f"✓ PyArrow {pyarrow.__version__} available\n")
except ImportError:
    print("⚠️  PyArrow not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pyarrow'])
    import pyarrow
    print(f"✓ Installed PyArrow {pyarrow.__version__}\n")

# Load cleaned datasets
data_cleaned = {}
processed_dir = Path('data/processed')

if processed_dir.exists():
    print("Loading cleaned datasets...\n")

    # Load parquet files
    for pq_file in processed_dir.glob('*_cleaned.parquet'):
        name = pq_file.stem.replace('_cleaned', '')
        try:
            df = pd.read_parquet(pq_file, engine='pyarrow')
            data_cleaned[name] = df
            print(f"✓ Loaded {name} (parquet): {df.shape[0]:,} rows × {df.shape[1]} cols")
        except Exception as e:
            print(f"⚠️  Failed to load {name} from parquet: {e}")

    # Load CSV files for any missing
    for csv_file in processed_dir.glob('*_cleaned.csv'):
        name = csv_file.stem.replace('_cleaned', '')
        if name not in data_cleaned:
            try:
                df = pd.read_csv(csv_file)
                data_cleaned[name] = df
                print(f"✓ Loaded {name} (CSV): {df.shape[0]:,} rows × {df.shape[1]} cols")
            except Exception as e:
                print(f"⚠️  Failed to load {name} from CSV: {e}")

    print(f"\n✓ Loaded {len(data_cleaned)} dataset(s)\n")
else:
    print("⚠️  data/processed not found\n")

# DIAGNOSTICS
print("="*80)
print("DIAGNOSTIC REPORT")
print("="*80 + "\n")

print(f"Type: {type(data_cleaned)}")
print(f"Keys: {list(data_cleaned.keys())}")
print(f"Count: {len(data_cleaned)}\n")

if data_cleaned:
    for name, df in data_cleaned.items():
        print(f"{name}: {df.shape[0]:,} rows × {df.shape[1]} cols")

print("\n" + "="*80 + "\n")

# MERGE LOGIC (from merge_cell_code.py)
exec(open('merge_cell_code.py').read())

# SAVE MODEL INPUT
print("\n" + "="*80)
print("SAVING MODEL INPUT")
print("="*80 + "\n")

if model_input is not None and len(model_input) > 0:
    # Save parquet
    try:
        parquet_path = processed_dir / 'model_input.parquet'
        model_input.to_parquet(parquet_path, engine='pyarrow', index=False)
        print(f"✓ Saved Parquet: {parquet_path}")
        print(f"  Size: {parquet_path.stat().st_size / 1024**2:.2f} MB\n")
    except Exception as e:
        print(f"⚠️  Failed to save Parquet: {e}\n")

    # Save CSV
    try:
        csv_path = processed_dir / 'model_input.csv'
        model_input.to_csv(csv_path, index=False)
        print(f"✓ Saved CSV: {csv_path}")
        print(f"  Size: {csv_path.stat().st_size / 1024**2:.2f} MB\n")
    except Exception as e:
        print(f"⚠️  Failed to save CSV: {e}\n")
else:
    print("⚠️  model_input is empty - nothing to save\n")

print("="*80)
print("✓ TEST COMPLETE")
print("="*80)
