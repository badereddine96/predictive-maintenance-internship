"""
Extended cleaning cells for 01b_data_cleaning.ipynb
Add these cells after the basic cleaning sections and before the merge section.
"""

# ============================================================================
# CELL: Key Normalization Function
# ============================================================================

def normalize_table_keys(df, table_name):
    """
    Normalize key columns across all tables to standard names.

    Args:
        df: DataFrame to normalize
        table_name: Name of the table for context

    Returns:
        Normalized DataFrame
    """
    df = df.copy()

    # TIME KEY NORMALIZATION -> 'timestamp'
    time_patterns = ['timestamp', 'datetime', 'time', 'date', 'hour', 'recordtime']
    for pattern in time_patterns:
        matching_cols = [col for col in df.columns if pattern.lower() in col.lower()]
        if matching_cols:
            # Take first matching column
            time_col = matching_cols[0]
            try:
                # Parse as datetime
                temp_timestamp = pd.to_datetime(df[time_col], errors='coerce')

                # Ensure UTC timezone
                if temp_timestamp.dt.tz is None:
                    temp_timestamp = temp_timestamp.dt.tz_localize('UTC')
                else:
                    temp_timestamp = temp_timestamp.dt.tz_convert('UTC')

                # If column already named 'timestamp', update it; otherwise create new
                if time_col == 'timestamp':
                    df['timestamp'] = temp_timestamp
                    print(f"  ✓ Converted 'timestamp' to datetime (UTC)")
                else:
                    df['timestamp'] = temp_timestamp
                    print(f"  ✓ Normalized '{time_col}' -> 'timestamp' (datetime UTC)")

                break
            except Exception as e:
                print(f"  ⚠️  Could not parse '{time_col}' as datetime: {e}")

    # MACHINE KEY NORMALIZATION -> 'machine_id'
    machine_patterns = ['machine', 'equipment', 'asset', 'device', 'line']
    for pattern in machine_patterns:
        matching_cols = [col for col in df.columns
                        if pattern.lower() in col.lower() and
                        ('id' in col.lower() or 'name' in col.lower() or col.lower() == pattern.lower())]
        if matching_cols and 'machine_id' not in df.columns:
            machine_col = matching_cols[0]
            df['machine_id'] = df[machine_col].astype(str).str.strip().str.lower()
            print(f"  ✓ Normalized '{machine_col}' -> 'machine_id' (string)")
            break

    # SENSOR KEY NORMALIZATION -> 'sensor_id'
    sensor_patterns = ['sensor', 'point']
    for pattern in sensor_patterns:
        matching_cols = [col for col in df.columns
                        if pattern.lower() in col.lower() and
                        ('id' in col.lower() or 'name' in col.lower())]
        if matching_cols and 'sensor_id' not in df.columns:
            sensor_col = matching_cols[0]
            df['sensor_id'] = df[sensor_col].astype(str).str.strip().str.lower()
            print(f"  ✓ Normalized '{sensor_col}' -> 'sensor_id' (string)")
            break

    return df


# ============================================================================
# CELL: Table-Specific Cleaning
# ============================================================================

print("="*80)
print("TABLE-SPECIFIC CLEANING AND KEY NORMALIZATION")
print("="*80 + "\n")

# Expected tables
expected_tables = [
    'sensor_telemetry', 'production_logs_hourly', 'quality_control',
    'maintenance_schedule', 'fault_stop_logs', 'environmental_conditions',
    'operator_shift_reports', 'machine_metadata', 'parts_inventory'
]

# Track which tables we have
available_tables = list(data_cleaned.keys())
print(f"Available tables: {len(available_tables)}")
print(f"Expected tables: {len(expected_tables)}")
print()

# Process each table
normalized_data = {}

for table_name in expected_tables:
    if table_name not in data_cleaned:
        print(f"⚠️  {table_name}: NOT FOUND - skipping")
        continue

    print(f"\n{'='*80}")
    print(f"PROCESSING: {table_name}")
    print(f"{'='*80}")

    df = data_cleaned[table_name].copy()
    print(f"Original shape: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"Original columns: {list(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
    print()

    # Normalize keys
    print("Normalizing keys...")
    df = normalize_table_keys(df, table_name)
    print()

    # Table-specific cleaning
    if table_name == 'sensor_telemetry':
        # High-frequency sensor data - might need downsampling
        print("Specific cleaning: sensor_telemetry")
        # Ensure numeric sensor values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        print(f"  Numeric columns: {len(numeric_cols)}")

    elif table_name == 'production_logs_hourly':
        print("Specific cleaning: production_logs_hourly")
        # Production metrics - ensure counts are non-negative
        for col in df.select_dtypes(include=[np.number]).columns:
            if 'count' in col.lower() or 'units' in col.lower():
                df[col] = df[col].clip(lower=0)
                print(f"  Clipped '{col}' to non-negative")

    elif table_name == 'fault_stop_logs':
        print("Specific cleaning: fault_stop_logs")
        # Fault logs - will be used for creating target
        # Ensure fault duration is positive
        duration_cols = [c for c in df.columns if 'duration' in c.lower()]
        for col in duration_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].clip(lower=0)
                print(f"  Clipped '{col}' to non-negative")

    elif table_name == 'maintenance_schedule':
        print("Specific cleaning: maintenance_schedule")
        # Maintenance records - useful for target creation
        pass

    elif table_name == 'machine_metadata':
        print("Specific cleaning: machine_metadata")
        # Reference data - no time dimension
        print(f"  Reference table with {len(df)} machines")

    # Store normalized version
    normalized_data[table_name] = df
    print(f"\n✓ Processed {table_name}: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # Show normalized keys
    key_cols = [c for c in ['timestamp', 'machine_id', 'sensor_id'] if c in df.columns]
    if key_cols:
        print(f"  Available keys: {key_cols}")

print("\n" + "="*80)
print(f"✓ Processed {len(normalized_data)} tables")
print("="*80)


# ============================================================================
# CELL: Save Normalized Tables
# ============================================================================

print("\n" + "="*80)
print("SAVING NORMALIZED TABLES")
print("="*80 + "\n")

# Ensure PROC_DIR exists
PROC_DIR.mkdir(parents=True, exist_ok=True)

saved_tables = []
total_size = 0

for table_name, df in normalized_data.items():
    try:
        # Save as Parquet (primary format)
        pq_path = PROC_DIR / f"{table_name}_cleaned.parquet"
        df.to_parquet(pq_path, engine='pyarrow', index=False)
        pq_size = pq_path.stat().st_size
        total_size += pq_size

        print(f"✓ Saved {table_name}")
        print(f"  Path: {pq_path.relative_to(ROOT)}")
        print(f"  Size: {pq_size / 1024**2:.2f} MB")
        print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} cols\n")

        saved_tables.append(table_name)

    except Exception as e:
        print(f"✗ Failed to save {table_name}: {e}\n")

print("="*80)
print(f"✓ Saved {len(saved_tables)} tables")
print(f"Total size: {total_size / 1024**2:.2f} MB")
print("="*80)


# ============================================================================
# CELL: Intelligent Merge Strategy
# ============================================================================

print("\n" + "="*80)
print("BUILDING MODEL INPUT - INTELLIGENT MERGE")
print("="*80 + "\n")

model_input = None

# Step 1: Choose granular anchor table
print("Step 1: Selecting anchor table...\n")

granular_priority = ['sensor_telemetry', 'production_logs_hourly', 'quality_control']
anchor_name = None
anchor_df = None

for candidate in granular_priority:
    if candidate in normalized_data:
        anchor_name = candidate
        anchor_df = normalized_data[candidate].copy()
        print(f"✓ Selected anchor: {anchor_name}")
        print(f"  Shape: {anchor_df.shape[0]:,} rows × {anchor_df.shape[1]} cols")
        print(f"  Keys: {[c for c in ['timestamp', 'machine_id', 'sensor_id'] if c in anchor_df.columns]}")
        break

if anchor_df is None:
    print("⚠️  No granular table found. Using largest available table.")
    # Find largest table
    max_rows = 0
    for name, df in normalized_data.items():
        if len(df) > max_rows:
            anchor_name = name
            anchor_df = df.copy()
            max_rows = len(df)

    if anchor_df is not None:
        print(f"✓ Using {anchor_name} as anchor ({max_rows:,} rows)")

if anchor_df is None:
    print("✗ No suitable anchor table found!")
    model_input = pd.DataFrame()
else:
    model_input = anchor_df
    print()

    # Step 2: Determine merge keys
    print("Step 2: Determining merge strategy...\n")

    anchor_keys = set([c for c in ['timestamp', 'machine_id', 'sensor_id'] if c in model_input.columns])
    print(f"Anchor keys: {anchor_keys}\n")

    # Step 3: Merge other tables
    print("Step 3: Merging additional tables...\n")

    merged_count = 0
    skipped = []

    for table_name, df in normalized_data.items():
        if table_name == anchor_name:
            continue

        # Find common keys
        table_keys = set([c for c in ['timestamp', 'machine_id', 'sensor_id'] if c in df.columns])
        common_keys = list(anchor_keys.intersection(table_keys))

        if not common_keys:
            print(f"  Skipping {table_name} - no common keys")
            skipped.append(table_name)
            continue

        # Special handling for reference tables (no timestamp)
        if 'machine_metadata' in table_name or 'parts_inventory' in table_name:
            # These are reference tables - use only machine_id
            if 'machine_id' in common_keys:
                common_keys = ['machine_id']

        try:
            print(f"  Merging {table_name} on {common_keys}...")

            before_shape = model_input.shape

            # LEFT JOIN to preserve anchor granularity
            model_input = pd.merge(
                model_input,
                df,
                on=common_keys,
                how='left',
                suffixes=('', f'_{table_name}')
            )

            after_shape = model_input.shape
            print(f"    ✓ Success: {before_shape} -> {after_shape}")
            merged_count += 1

        except Exception as e:
            print(f"    ✗ Failed: {e}")
            skipped.append(table_name)

    print(f"\n✓ Merged {merged_count} tables into anchor")
    if skipped:
        print(f"  Skipped: {', '.join(skipped)}")


# ============================================================================
# CELL: Create Target Column
# ============================================================================

print("\n" + "="*80)
print("CREATING TARGET COLUMN FOR FAILURE PREDICTION")
print("="*80 + "\n")

# Strategy: Create binary target from fault_stop_logs
if 'fault_stop_logs' in normalized_data:
    print("Creating target from fault_stop_logs...")

    fault_logs = normalized_data['fault_stop_logs'].copy()

    # Find columns that might indicate severity or duration
    duration_cols = [c for c in fault_logs.columns if 'duration' in c.lower()]
    severity_cols = [c for c in fault_logs.columns if 'severity' in c.lower() or 'type' in c.lower()]

    # Create failure indicator in fault logs
    fault_logs['is_failure'] = 1

    # Aggregate by timestamp and machine_id
    key_cols = [c for c in ['timestamp', 'machine_id'] if c in fault_logs.columns]

    if key_cols:
        # Group faults
        fault_summary = fault_logs.groupby(key_cols).agg({
            'is_failure': 'max',  # 1 if any failure
        }).reset_index()

        print(f"  Found {len(fault_summary):,} failure events")
        print(f"  Merging keys: {key_cols}")

        # Merge with model_input
        if all(k in model_input.columns for k in key_cols):
            # Mark existing failures
            model_input = pd.merge(
                model_input,
                fault_summary,
                on=key_cols,
                how='left'
            )

            # Fill NaN with 0 (no failure)
            model_input['target'] = model_input['is_failure'].fillna(0).astype(int)
            model_input.drop('is_failure', axis=1, inplace=True, errors='ignore')

            failure_rate = model_input['target'].mean()
            print(f"  ✓ Created 'target' column")
            print(f"  Failure rate: {failure_rate:.2%} ({model_input['target'].sum():,} failures)")
        else:
            print(f"  ⚠️  Keys {key_cols} not in model_input - cannot create target")
            model_input['target'] = 0
    else:
        print("  ⚠️  No suitable keys in fault_stop_logs")
        model_input['target'] = 0

elif 'maintenance_schedule' in normalized_data:
    print("Creating target from maintenance_schedule...")

    maint = normalized_data['maintenance_schedule'].copy()

    # Look for unplanned/emergency maintenance
    type_cols = [c for c in maint.columns if 'type' in c.lower()]

    if type_cols:
        # Mark unplanned maintenance as failures
        maint['is_failure'] = maint[type_cols[0]].str.lower().str.contains(
            'unplanned|emergency|breakdown|failure', na=False
        ).astype(int)

        key_cols = [c for c in ['timestamp', 'machine_id'] if c in maint.columns]

        if key_cols and all(k in model_input.columns for k in key_cols):
            maint_summary = maint.groupby(key_cols).agg({
                'is_failure': 'max'
            }).reset_index()

            model_input = pd.merge(
                model_input,
                maint_summary,
                on=key_cols,
                how='left'
            )

            model_input['target'] = model_input['is_failure'].fillna(0).astype(int)
            model_input.drop('is_failure', axis=1, inplace=True, errors='ignore')

            print(f"  ✓ Created 'target' from maintenance type")
            print(f"  Failure rate: {model_input['target'].mean():.2%}")
        else:
            print("  ⚠️  Cannot match keys")
            model_input['target'] = 0
    else:
        print("  ⚠️  No type column in maintenance_schedule")
        model_input['target'] = 0

else:
    print("⚠️  No fault_stop_logs or maintenance_schedule found")
    print("  Creating placeholder target column (all zeros)")
    model_input['target'] = 0

print("\n" + "="*80)


# ============================================================================
# CELL: Final Model Input Summary and Save
# ============================================================================

print("\n" + "="*80)
print("FINAL MODEL INPUT SUMMARY")
print("="*80 + "\n")

# Summary statistics
print(f"Shape: {model_input.shape[0]:,} rows × {model_input.shape[1]} columns")
print(f"Memory usage: {model_input.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n")

print("Column types:")
print(model_input.dtypes.value_counts())
print()

# Key columns
key_cols = [c for c in ['timestamp', 'machine_id', 'sensor_id', 'target'] if c in model_input.columns]
if key_cols:
    print(f"Key columns present: {key_cols}")
else:
    print("⚠️  Warning: Some key columns missing")
print()

# Target statistics
if 'target' in model_input.columns:
    print("Target distribution:")
    print(model_input['target'].value_counts().sort_index())
    print(f"Failure rate: {model_input['target'].mean():.2%}")
else:
    print("⚠️  No target column created")
print()

# Save model_input
print("Saving model_input...")
print()

# Parquet
try:
    pq_path = PROC_DIR / 'model_input.parquet'
    model_input.to_parquet(pq_path, engine='pyarrow', index=False)
    pq_size = pq_path.stat().st_size
    print(f"✓ Parquet: {pq_path.relative_to(ROOT)}")
    print(f"  Size: {pq_size / 1024**2:.2f} MB")
except Exception as e:
    print(f"✗ Parquet save failed: {e}")

# CSV
try:
    csv_path = PROC_DIR / 'model_input.csv'
    model_input.to_csv(csv_path, index=False)
    csv_size = csv_path.stat().st_size
    print(f"✓ CSV: {csv_path.relative_to(ROOT)}")
    print(f"  Size: {csv_size / 1024**2:.2f} MB")
except Exception as e:
    print(f"✗ CSV save failed: {e}")

print("\n" + "="*80)
print("✓ MODEL INPUT CREATION COMPLETE")
print("="*80)
