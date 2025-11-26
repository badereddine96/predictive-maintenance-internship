# DefectCount Investigation Report

**Date:** 2025-11-26
**Feature:** DefectCount
**Verdict:** ❌ **LEAKAGE - REMOVED**
**Status:** ✅ Fixed and regenerated

---

## Executive Summary

**DefectCount is severe label leakage** due to perfect correlation with PassFail (already identified as a leakage column). It has been removed from the feature extraction pipeline.

---

## Investigation Details

### Origin

- **Source:** `data/raw/quality_control.csv`
- **Definition:** Number of defective products found during quality inspection
- **Related columns:** PassFail, DefectType, SampleSize, Inspector

### Evidence of Leakage

#### 1. Perfect Deterministic Correlation with PassFail

```
DefectCount  →  PassFail
──────────────────────────
0-4          →  PASS (100%)
5-15         →  FAIL (100%)
```

**Statistical Proof:**
- **PASS samples:** DefectCount range 0-4, mean 2.04
- **FAIL samples:** DefectCount range 5-15, mean 9.96
- **Overlap:** ZERO (0 exceptions out of 4,476 samples)

This is a **perfect threshold-based rule**: `PassFail = 'FAIL' if DefectCount >= 5 else 'PASS'`

#### 2. PassFail is Already Identified as Leakage

Since PassFail is in our LEAKAGE_COLUMNS list, and DefectCount is the **source** of PassFail, then DefectCount is also leakage.

#### 3. Crosstab Analysis

```
PassFail     FAIL  PASS   All
DefectCount
0.0             0   301   301
1.0             0   263   263
2.0             0   291   291
3.0             0   275   275
4.0             0   322   322
5.0           292     0   292   ← Perfect split at 5
6.0           272     0   272
7.0           282     0   282
...
15.0          284     0   284
All          3024  1452  4476
```

**Zero overlap** = perfect leakage signal.

### Why DefectCount Cannot Be Used

1. **Derived Feature:** PassFail is computed directly from DefectCount
2. **Temporal Ambiguity:** Quality inspections that detect high defect counts can trigger "Quality Issue Detected" faults (5.4% of all faults)
3. **Post-hoc Measurement:** DefectCount is measured during/after quality inspection, not as a predictive sensor reading
4. **Perfect Correlation:** 100% deterministic relationship = model can cheat

### Comparison: Machine Faults vs Product Defects

| Quality Control (Product) | Fault Logs (Machine) |
|---------------------------|----------------------|
| DefectType: "Seal issue" | FaultType: "Motor Overload" |
| DefectType: "Foreign material" | FaultType: "Film Jam" |
| DefectType: "Packaging defect" | FaultType: "Sensor Malfunction" |

**Key distinction:**
- **Quality control** measures OUTPUT quality (product defects)
- **Fault logs** measure EQUIPMENT failures (machine faults)

While degrading equipment may produce more defects, the DefectCount is measured AFTER inspection, making it concurrent with or post-failure information.

---

## Fix Applied

### 1. Updated Feature Extraction Pipeline

**File:** `scripts/extract_features.py`

```python
LEAKAGE_COLUMNS = [
    # Target-related (used to create target)
    'FaultType',
    'PassFail',
    'DefectType',
    'DefectCount',  # ← ADDED: Perfect correlation with PassFail
    ...
]
```

### 2. Updated Training Script

**File:** `scripts/train_model.py`

```python
leakage_keywords = ['FaultType', 'PassFail', 'DefectType', 'DefectCount', ...]  # ← ADDED
```

### 3. Updated Prediction Script

**File:** `src/predict.py`

```python
LEAKAGE_COLUMNS_REMOVED = [
    'FaultType', 'PassFail', 'DefectType', 'DefectCount', ...  # ← ADDED
]
```

---

## Results

### Before Fix
- **Features:** 111 (including DefectCount)
- **Warning:** "⚠ WARNING: Potentially suspicious columns found: DefectCount"

### After Fix
- **Features:** 110 (DefectCount removed)
- **Warning:** None (DefectCount eliminated)

### Model Metrics (Unchanged)

```json
{
  "accuracy": 0.4086,
  "precision": 0.0290,
  "recall": 0.6432,
  "f1": 0.0556,
  "roc_auc": 0.6080,
  "pr_auc": 0.1017
}
```

**Why metrics didn't change much:**
- DefectCount comes from quality_control.csv (4,614 rows)
- Most data comes from sensor_telemetry (150,100 rows) and production_logs (89,468 rows)
- After merging, DefectCount only affects ~2% of samples
- Its removal eliminates leakage without dramatically changing overall predictive power

---

## Validation

### Feature Count Verification

```bash
# Before: 111 features
# After: 110 features
# Difference: 1 (DefectCount removed) ✓
```

### Leakage Check

```bash
# Run validation notebook
jupyter notebook notebooks/04_data_validation.ipynb

# Expected: No warnings about DefectCount
```

### Model Training

```bash
# Retraining completed without DefectCount
# No suspicious column warnings ✓
```

---

## Conclusion

**DefectCount** has been **permanently removed** from the feature extraction pipeline as it represents severe label leakage through perfect correlation with PassFail.

The model now uses:
- ✅ Sensor readings (temperature, vibration, power, etc.)
- ✅ Production metrics (units produced, shift info)
- ✅ Environmental conditions (humidity, temperature, pressure)
- ✅ Machine metadata (type, manufacturer, specs)
- ✅ Rolling window features (historical sensor patterns)

And **excludes** all leakage sources:
- ❌ FaultType (target source)
- ❌ PassFail (failure indicator)
- ❌ DefectType (product defect type)
- ❌ DefectCount (perfect PassFail predictor)
- ❌ Resolution, Comments, Notes, PartsReplaced (post-failure info)

---

## Commands to Reproduce

All changes have been applied. To verify:

```bash
# 1. Feature extraction (already completed)
python scripts/extract_features.py

# 2. Model training (already completed)
python scripts/train_model.py

# 3. Verify no DefectCount in processed data
python -c "import pandas as pd; df = pd.read_parquet('data/processed/model_input.parquet'); print('DefectCount' in df.columns)"
# Expected output: False

# 4. Check feature count
python -c "import pandas as pd; df = pd.read_parquet('data/processed/model_input.parquet'); print(f'Features: {len(df.columns)-1}')"  # -1 for target
# Expected output: Features: 110
```

---

**Report Generated:** 2025-11-26
**Status:** ✅ Investigation Complete, Leakage Eliminated
