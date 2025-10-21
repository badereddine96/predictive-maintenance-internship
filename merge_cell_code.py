# ROBUST MERGE LOGIC - Replace cell-25 with this

# Helper function to normalize key columns
def normalize_keys(df, time_keys=['timestamp', 'datetime', 'time', 'date'],
                   id_keys=['equipment_id', 'machine_id', 'asset_id', 'device_id', 'sensor_id', 'line_id']):
    """Normalize common key column names to standard names."""
    df = df.copy()

    # Normalize time keys
    for time_key in time_keys:
        matching_cols = [col for col in df.columns if time_key.lower() in col.lower()]
        if matching_cols and 'timestamp' not in df.columns:
            df['timestamp'] = df[matching_cols[0]]
            break

    # Normalize ID keys
    for id_key in id_keys:
        matching_cols = [col for col in df.columns if id_key.lower() in col.lower()]
        if matching_cols:
            # Use the actual column name as normalized name
            normalized_name = id_key
            if normalized_name not in df.columns and matching_cols:
                df[normalized_name] = df[matching_cols[0]]

    return df

print("="*80)
print("CREATING UNIFIED MODEL INPUT")
print("="*80 + "\n")

model_input = None

if len(data_cleaned) == 0:
    print("⚠️  No cleaned datasets available")
    print("Creating empty placeholder DataFrame\n")
    model_input = pd.DataFrame()

elif len(data_cleaned) == 1:
    # Single dataset - use as-is
    name = list(data_cleaned.keys())[0]
    model_input = data_cleaned[name].copy()
    print(f"✓ Single dataset detected: {name}")
    print(f"  Shape: {model_input.shape[0]:,} rows × {model_input.shape[1]} columns\n")

else:
    # Multiple datasets - attempt intelligent merge
    print(f"Processing {len(data_cleaned)} datasets for merging...\n")

    # Step 1: Choose anchor table (largest from priority list)
    priority_tables = ['sensor_telemetry', 'production_logs_hourly', 'quality_control']
    anchor_name = None
    max_rows = 0

    # First try priority tables
    for priority in priority_tables:
        if priority in data_cleaned:
            rows = len(data_cleaned[priority])
            if rows > max_rows:
                anchor_name = priority
                max_rows = rows

    # If no priority table found, use largest table
    if anchor_name is None:
        for name, df in data_cleaned.items():
            if len(df) > max_rows:
                anchor_name = name
                max_rows = len(df)

    if anchor_name is None or max_rows == 0:
        print("⚠️  No suitable anchor table found. Using concatenation.\n")
        anchor_name = None
    else:
        print(f"✓ Selected anchor table: {anchor_name} ({max_rows:,} rows)\n")

    # Step 2: Normalize keys across all datasets
    print("Normalizing key columns...\n")
    normalized_data = {}
    for name, df in data_cleaned.items():
        normalized_data[name] = normalize_keys(df)
        print(f"  {name}: columns = {list(normalized_data[name].columns[:5])}...")

    print()

    # Step 3: Attempt to merge or concatenate
    if anchor_name:
        # Start with anchor
        model_input = normalized_data[anchor_name].copy()
        merged_count = 0
        skipped = []

        print(f"Starting with anchor: {anchor_name}\n")

        # Merge other tables
        for name, df in normalized_data.items():
            if name == anchor_name:
                continue

            # Find common merge keys
            anchor_cols = set(model_input.columns)
            other_cols = set(df.columns)
            common_cols = anchor_cols.intersection(other_cols)

            # Filter to actual key columns
            key_candidates = ['timestamp', 'machine_id', 'equipment_id', 'sensor_id',
                            'device_id', 'asset_id', 'line_id']
            merge_keys = [k for k in key_candidates if k in common_cols]

            if merge_keys:
                try:
                    print(f"  Merging {name} on {merge_keys}...")
                    model_input = pd.merge(
                        model_input,
                        df,
                        on=merge_keys,
                        how='left',
                        suffixes=('', f'_{name}')
                    )
                    merged_count += 1
                    print(f"    ✓ Success. Shape now: {model_input.shape}\n")
                except Exception as e:
                    print(f"    ✗ Failed: {e}\n")
                    skipped.append(name)
            else:
                print(f"  Skipping {name} - no compatible keys\n")
                skipped.append(name)

        print(f"✓ Merged {merged_count} datasets into anchor")
        if skipped:
            print(f"  Skipped {len(skipped)} datasets: {', '.join(skipped)}")
        print()

    # Fallback: concatenation if merge failed or no anchor
    if model_input is None or len(model_input) == 0:
        print("Using vertical concatenation as fallback...\n")
        datasets_with_source = []
        for name, df in data_cleaned.items():
            df_copy = df.copy()
            df_copy['source_dataset'] = name
            datasets_with_source.append(df_copy)

        model_input = pd.concat(datasets_with_source, axis=0, ignore_index=True)
        print(f"✓ Concatenated {len(data_cleaned)} datasets")
        print(f"  Added 'source_dataset' column\n")

# Guarantee model_input exists
if model_input is None or len(model_input) == 0:
    print("⚠️  WARNING: Merge/concatenation failed. Using largest single table.\n")
    if data_cleaned:
        # Find largest table
        largest_name = max(data_cleaned.items(), key=lambda x: len(x[1]))[0]
        model_input = data_cleaned[largest_name].copy()
        print(f"✓ Using {largest_name} as model_input ({len(model_input):,} rows)\n")
    else:
        # Last resort: empty DataFrame
        model_input = pd.DataFrame()
        print("✗ No data available. Created empty DataFrame.\n")

# Print summary
print("="*80)
print("MODEL INPUT SUMMARY")
print("="*80)
print(f"\nShape: {model_input.shape[0]:,} rows × {model_input.shape[1]} columns")
if len(model_input) > 0:
    print(f"\nColumn types:")
    print(model_input.dtypes.value_counts())
    print(f"\nMemory usage: {model_input.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nFirst few columns: {list(model_input.columns[:10])}")
print("\n" + "="*80)
