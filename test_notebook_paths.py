#!/usr/bin/env python
"""
Test script to verify the notebook path setup works correctly.
This simulates the notebook cells with path detection and saving.
"""

import os
import sys
from pathlib import Path
import pandas as pd

print("="*80)
print("TESTING NOTEBOOK PATH SETUP")
print("="*80 + "\n")

# Simulate cell 0: Project root detection
print("Step 1: Finding project root...")
current_path = Path.cwd()
project_root = None

# Search upwards
search_path = current_path
while search_path != search_path.parent:
    if search_path.name == 'predictive-maintenance-project':
        project_root = search_path
        break
    search_path = search_path.parent

if project_root is None:
    print(f"⚠️  Using current directory: {current_path}")
    project_root = current_path
else:
    print(f"✓ Found project root: {project_root}")

os.chdir(project_root)
print(f"✓ Changed to: {os.getcwd()}\n")

# Define paths
ROOT = Path(project_root)
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROC_DIR = DATA_DIR / 'processed'
REPORTS_DIR = ROOT / 'reports'
SRC_DIR = ROOT / 'src'

# Create directories
PROC_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

print("Project Paths:")
print(f"  ROOT:        {ROOT}")
print(f"  PROC_DIR:    {PROC_DIR}")
print(f"  REPORTS_DIR: {REPORTS_DIR}\n")

# Verify permissions
print("Directory Status:")
print(f"  PROC_DIR exists:    {PROC_DIR.exists()}")
print(f"  PROC_DIR writable:  {os.access(PROC_DIR, os.W_OK)}")
print(f"  REPORTS_DIR exists: {REPORTS_DIR.exists()}")
print(f"  REPORTS_DIR writable: {os.access(REPORTS_DIR, os.W_OK)}\n")

# Test: Create a dummy file
print("Step 2: Testing file write permissions...")
test_file = PROC_DIR / 'test_write.txt'
try:
    with open(test_file, 'w') as f:
        f.write("Test write successful")
    print(f"✓ Write test passed: {test_file}")
    test_file.unlink()  # Clean up
    print(f"✓ Cleanup successful\n")
except Exception as e:
    print(f"✗ Write test FAILED: {e}\n")
    sys.exit(1)

# Test: Load existing cleaned data if available
print("Step 3: Testing data loading...")
data_cleaned = {}

for csv_file in PROC_DIR.glob('*_cleaned.csv'):
    name = csv_file.stem.replace('_cleaned', '')
    try:
        df = pd.read_csv(csv_file)
        data_cleaned[name] = df
        print(f"✓ Loaded {name}: {df.shape[0]} rows × {df.shape[1]} cols")
    except Exception as e:
        print(f"⚠️  Failed to load {name}: {e}")

if data_cleaned:
    print(f"\n✓ Loaded {len(data_cleaned)} dataset(s)")
else:
    print("\n⚠️  No cleaned datasets found (expected if first run)")

# Test: Try loading pyarrow
print("\nStep 4: Checking PyArrow...")
try:
    import pyarrow
    print(f"✓ PyArrow {pyarrow.__version__} available")
    pyarrow_available = True
except ImportError:
    print("⚠️  PyArrow not available")
    pyarrow_available = False

# Test: Save a test dataframe
print("\nStep 5: Testing save functionality...")
test_df = pd.DataFrame({
    'col1': [1, 2, 3],
    'col2': ['a', 'b', 'c']
})

try:
    csv_path = PROC_DIR / 'test_save.csv'
    test_df.to_csv(csv_path, index=False)
    csv_size = csv_path.stat().st_size
    print(f"✓ CSV save successful: {csv_path.relative_to(ROOT)} ({csv_size} bytes)")

    if pyarrow_available:
        pq_path = PROC_DIR / 'test_save.parquet'
        test_df.to_parquet(pq_path, engine='pyarrow', index=False)
        pq_size = pq_path.stat().st_size
        print(f"✓ Parquet save successful: {pq_path.relative_to(ROOT)} ({pq_size} bytes)")
        pq_path.unlink()  # Clean up

    csv_path.unlink()  # Clean up
    print("✓ Cleanup successful\n")

except Exception as e:
    print(f"✗ Save test FAILED: {e}\n")
    sys.exit(1)

# Summary
print("="*80)
print("SUMMARY")
print("="*80)
print(f"✓ Working directory: {os.getcwd()}")
print(f"✓ PROC_DIR writable: {PROC_DIR}")
print(f"✓ PyArrow engine: {'available' if pyarrow_available else 'not available'}")
print(f"✓ File save/load: working")
print(f"✓ Existing datasets: {len(data_cleaned)}")

# Check total size of PROC_DIR
if PROC_DIR.exists():
    total_size = sum(f.stat().st_size for f in PROC_DIR.rglob('*') if f.is_file())
    print(f"✓ Total PROC_DIR size: {total_size / 1024**2:.2f} MB")

print("\n" + "="*80)
print("✓ ALL TESTS PASSED - Notebook paths are configured correctly!")
print("="*80)
