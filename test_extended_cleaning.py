#!/usr/bin/env python
"""
Test the extended cleaning logic with actual data.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Setup paths
os.chdir('/home/bader/predictive-maintenance-project')
ROOT = Path.cwd()
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROC_DIR = DATA_DIR / 'processed'
REPORTS_DIR = ROOT / 'reports'
SRC_DIR = ROOT / 'src'

sys.path.insert(0, str(SRC_DIR))

from data_utils import load_all_raw

print("="*80)
print("TESTING EXTENDED CLEANING LOGIC")
print("="*80 + "\n")

# Load raw data
print("Loading raw data...")
data_raw = load_all_raw()
print(f"\n✓ Loaded {len(data_raw)} raw dataset(s)\n")

if not data_raw:
    print("⚠️  No raw data found. Creating sample data for testing...\n")

    # Create sample data for testing
    data_raw = {}

    # sensor_telemetry
    dates = pd.date_range('2024-01-01', periods=1000, freq='15min')
    data_raw['sensor_telemetry'] = pd.DataFrame({
        'RecordTime': dates,
        'MachineID': np.random.choice(['m001', 'm002', 'm003'], 1000),
        'SensorID': np.random.choice(['s001', 's002', 's003'], 1000),
        'temperature_C': np.random.normal(70, 10, 1000),
        'vibration_mm_s': np.random.exponential(2, 1000),
        'power_consumption_kW': np.random.normal(25, 5, 1000)
    })

    # production_logs_hourly
    dates_hourly = pd.date_range('2024-01-01', periods=240, freq='H')
    data_raw['production_logs_hourly'] = pd.DataFrame({
        'DateTime': dates_hourly,
        'MachineID': np.random.choice(['m001', 'm002', 'm003'], 240),
        'UnitsProduced': np.random.poisson(100, 240),
        'QualityCheck': np.random.choice(['PASS', 'FAIL'], 240, p=[0.95, 0.05])
    })

    # fault_stop_logs
    fault_dates = pd.to_datetime(np.random.choice(dates, 50))
    data_raw['fault_stop_logs'] = pd.DataFrame({
        'Timestamp': fault_dates,
        'MachineID': np.random.choice(['m001', 'm002', 'm003'], 50),
        'FaultType': np.random.choice(['Motor', 'Sensor', 'Mechanical'], 50),
        'Duration_minutes': np.random.exponential(30, 50)
    })

    # machine_metadata
    data_raw['machine_metadata'] = pd.DataFrame({
        'MachineID': ['m001', 'm002', 'm003'],
        'Type': ['CNC', 'Press', 'CNC'],
        'MaxSpeed_units_per_min': [500, 300, 550],
        'NominalPower_kW': [30, 25, 35]
    })

    print(f"✓ Created {len(data_raw)} sample datasets for testing\n")

# Apply basic cleaning (from original notebook)
data_cleaned = {}

for name, df in data_raw.items():
    # Basic deduplication
    df_clean = df.drop_duplicates()

    # Lowercase string columns
    for col in df_clean.select_dtypes(include=['object']).columns:
        try:
            df_clean[col] = df_clean[col].str.lower()
        except:
            pass

    data_cleaned[name] = df_clean
    print(f"Basic cleaning: {name} - {df_clean.shape[0]} rows × {df_clean.shape[1]} cols")

print()

# Now run the extended cleaning logic
exec(open('extended_cleaning_cells.py').read())

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
