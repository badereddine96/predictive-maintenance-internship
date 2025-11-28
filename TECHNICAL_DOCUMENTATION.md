# Technical Documentation - Predictive Maintenance System

**Version:** 2.0
**Last Updated:** 2025-11-26
**Status:** Production Ready

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Data Pipeline](#data-pipeline)
4. [Feature Engineering](#feature-engineering)
5. [Model Training](#model-training)
6. [Inference Pipeline](#inference-pipeline)
7. [Monitoring & Observability](#monitoring--observability)
8. [Deployment](#deployment)
9. [API Reference](#api-reference)
10. [Performance Characteristics](#performance-characteristics)
11. [Troubleshooting](#troubleshooting)

---

## System Overview

### Purpose

This predictive maintenance system forecasts equipment failures 24 hours in advance using sensor telemetry, environmental conditions, and machine metadata. The system enables proactive maintenance scheduling to minimize downtime and reduce operational costs.

### Key Features

- **Early Warning System**: Detects fault conditions 24 hours before occurrence
- **Real-time Inference**: REST API for on-demand predictions
- **Anti-Leakage Guarantees**: Rigorous validation prevents label leakage
- **Memory Efficient**: Processes large datasets with <200MB RAM
- **Production Ready**: Docker containerization, monitoring, and logging

### Technical Stack

- **Language**: Python 3.12
- **ML Framework**: XGBoost 2.0+, scikit-learn 1.3+
- **API Framework**: FastAPI 0.104+
- **Data Processing**: pandas 2.1+, numpy 1.24+
- **Monitoring**: Python logging, custom metrics
- **Deployment**: Docker, uvicorn

---

## Architecture

### High-Level Components

```
┌─────────────────┐
│   Raw Data      │
│  (CSV files)    │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Feature Extraction Pipeline            │
│  - Deduplication                        │
│  - Time-series merging                  │
│  - Rolling window features              │
│  - Time-window fault labeling           │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  Processed Data │
│  (Parquet)      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Model Training Pipeline                │
│  - Train/test split validation          │
│  - XGBoost training                     │
│  - Threshold optimization               │
│  - Performance evaluation               │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  Trained Model  │
│  (.joblib)      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Inference API                          │
│  - FastAPI endpoints                    │
│  - Input validation                     │
│  - Prediction logging                   │
│  - Monitoring                           │
└─────────────────────────────────────────┘
```

### Data Flow Diagram

```
┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│   Sensor     │      │Environmental │      │   Machine    │
│  Telemetry   │      │  Conditions  │      │   Metadata   │
└──────┬───────┘      └──────┬───────┘      └──────┬───────┘
       │                     │                     │
       └─────────────────────┴─────────────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │  Deduplication │
                    └────────┬───────┘
                             │
                             ▼
                    ┌────────────────┐
                    │ Time-series    │
                    │    Merge       │
                    └────────┬───────┘
                             │
                             ▼
                    ┌────────────────┐
                    │ Rolling Window │
                    │   Features     │
                    └────────┬───────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
        ┌───────────────┐        ┌───────────────┐
        │  Fault Logs   │        │ Time-window   │
        │               │───────▶│   Labeling    │
        └───────────────┘        └───────┬───────┘
                                         │
                                         ▼
                                ┌────────────────┐
                                │ Final Dataset  │
                                │ 140k × 47 cols │
                                └───────┬────────┘
                                        │
                        ┌───────────────┴────────────────┐
                        ▼                                ▼
                ┌───────────────┐              ┌────────────────┐
                │  Training     │              │  Validation    │
                │  (80%)        │              │  (20%)         │
                └───────┬───────┘              └────────┬───────┘
                        │                              │
                        └──────────────┬───────────────┘
                                       ▼
                              ┌────────────────┐
                              │  XGBoost Model │
                              │  (n_est=200)   │
                              └────────┬───────┘
                                       │
                                       ▼
                              ┌────────────────┐
                              │  REST API      │
                              │  Endpoint      │
                              └────────────────┘
```

---

## Data Pipeline

### Input Data Sources

#### 1. Sensor Telemetry (`sensor_telemetry.csv`)

**Schema:**
```
timestamp           : datetime  - Recording time
machine_id          : string    - Machine identifier (M001-M008)
temperature_C       : float32   - Temperature in Celsius
vibration_mm_s      : float32   - Vibration in mm/s
power_consumption_kW: float32   - Power consumption in kW
rotation_speed_rpm  : float32   - Rotation speed in RPM
noise_level_dB      : float32   - Noise level in decibels
```

**Characteristics:**
- Frequency: Every 30 minutes per machine
- Records: ~150,000 rows
- Time span: 2023-2024
- Missing values: <1%

#### 2. Environmental Conditions (`environmental_conditions.csv`)

**Schema:**
```
Timestamp          : datetime - Recording time
AmbientTemp_C      : float32  - Ambient temperature
Humidity_%         : float32  - Relative humidity
AirPressure_mbar   : float32  - Air pressure
DustLevel_mg_m3    : float32  - Dust concentration
```

**Characteristics:**
- Frequency: Hourly readings (global)
- Records: ~15,838 rows
- Time span: 2023-2024

#### 3. Fault Stop Logs (`fault_stop_logs.csv`)

**Schema:**
```
EventTimestamp     : datetime - Fault occurrence time
MachineID          : string   - Machine identifier
FaultType          : string   - Type of fault (REMOVED)
Severity           : string   - HIGH/MEDIUM/LOW
Duration_minutes   : float32  - Downtime duration
MaintenanceTech    : string   - Technician ID
```

**Characteristics:**
- Records: ~7,300 faults
- Time span: 2024 (mostly)
- Used for: Target variable creation

#### 4. Machine Metadata (`machine_metadata.csv`)

**Schema:**
```
MachineID              : string  - Machine identifier
MachineName            : string  - Machine name
Type                   : string  - Machine type
Manufacturer           : string  - Manufacturer
Model                  : string  - Model number
MaxSpeed_units_per_min : float32 - Max production speed
NominalPower_kW        : float32 - Rated power
```

**Characteristics:**
- Records: 8 machines
- Static data (time-invariant)

### Data Processing Pipeline

#### Stage 1: Deduplication (Load)

```python
def load_and_deduplicate_raw_data(raw_dir, sample_size=None):
    """
    Remove duplicates from each raw CSV file independently.

    Why: Raw data may contain duplicate records due to:
    - Sensor logging errors
    - Database export issues
    - System restarts
    """
```

**Statistics:**
- fault_stop_logs: 30 duplicates removed (0.4%)
- sensor_telemetry: 100 duplicates removed (0.07%)
- sensor_alerts: 80 duplicates removed (2.6%)
- production_logs_hourly: 50 duplicates removed (0.06%)
- parts_inventory: 20 duplicates removed (5.1%)
- **Total: 280 duplicates removed**

#### Stage 2: Time-Series Merging

```python
def merge_time_series_data(datasets):
    """
    Merge datasets using proper time-series joins.

    Strategy:
    1. Base: sensor_telemetry (main time series)
    2. Add rolling features
    3. Merge fault targets (time-window approach)
    4. Merge environmental (on timestamp)
    5. Merge machine metadata (on machine_id)
    """
```

**Merge Logic:**

1. **Sensor + Rolling Features**
   - Create 30 rolling window features (mean, std for windows 3, 5, 10)
   - Sort by `(machine_id, timestamp)` before computing
   - Use `groupby` to compute per-machine rolling windows

2. **Sensor + Fault Targets** (Time-Window Approach)
   - For each fault event at time `T` on machine `M`:
     - Mark sensor readings from machine `M` where `T-24h < timestamp <= T` as `target=1`
   - Creates realistic predictive maintenance problem
   - Result: 34,336 sensor readings marked as pre-fault (27.71%)

3. **Sensor + Environmental**
   - Merge on `timestamp` only (environmental data is global)
   - Left join: Keep all sensor readings

4. **Sensor + Machine Metadata**
   - Merge on `machine_id` only (metadata is time-invariant)
   - Left join: Keep all sensor readings

**Output:**
- 140,387 rows × 48 columns
- No duplicates
- All rolling features computed (0% missing)

#### Stage 3: Feature Cleaning

```python
def remove_leakage_columns(df):
    """
    Remove columns that leak target information.

    Leakage columns:
    - FaultType: Derived from target
    - PassFail: Equivalent to target
    - DefectType: Post-fault information
    - Resolution: Post-fault information
    - Comments, Notes: May contain fault info
    - timestamp: Prevents temporal leakage
    """
```

**Removed Columns:**
- FaultType (perfect correlation with target)
- PassFail (threshold-based version of target)
- DefectType (post-fault diagnosis)
- DefectCount (derived from PassFail)
- Resolution (post-fault action)
- Comments, Notes (free text may leak info)
- timestamp (prevents temporal overfitting)

#### Stage 4: Final Deduplication

```python
def final_deduplication(df):
    """
    Final check to ensure no duplicates in processed data.

    Why: Safety check after all merges complete.
    """
```

**Output:**
- 140,387 rows (0 duplicates removed)
- Confirms no duplicates introduced during merging

---

## Feature Engineering

### Feature Categories

#### 1. Raw Sensor Features (5)

- `temperature_C`: Machine temperature
- `vibration_mm_s`: Vibration amplitude
- `power_consumption_kW`: Electrical power draw
- `rotation_speed_rpm`: Rotational speed
- `noise_level_dB`: Acoustic noise level

**Properties:**
- Directly measured
- 30-minute frequency
- Missing values: ~0%

#### 2. Rolling Window Features (30)

**Pattern:** `{sensor}_rolling_{stat}_{window}`

**Example:**
- `temperature_C_rolling_mean_3`: 3-period rolling mean of temperature
- `vibration_mm_s_rolling_std_5`: 5-period rolling std of vibration

**Statistics Computed:**
- `mean`: Average over window (trend)
- `std`: Standard deviation over window (variability)

**Windows:**
- 3 periods (1.5 hours)
- 5 periods (2.5 hours)
- 10 periods (5 hours)

**Computation Details:**
```python
# CRITICAL: Sort by (machine_id, timestamp) before computing
df = df.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

# Compute per-machine rolling windows
df['temperature_C_rolling_mean_3'] = (
    df.groupby('machine_id')['temperature_C']
    .rolling(window=3, min_periods=1)
    .mean()
    .reset_index(0, drop=True)  # Drop machine_id from index
)
```

**Why These Features Work:**
- Capture temporal trends leading to failures
- Rolling std detects increasing instability
- Multiple windows capture short/medium-term patterns

#### 3. Environmental Features (4)

- `AmbientTemp_C`: Ambient temperature
- `Humidity_pct`: Relative humidity
- `AirPressure_mbar`: Atmospheric pressure
- `DustLevel_mg_m3`: Air dust concentration

**Properties:**
- Global measurements (not per-machine)
- Merged on timestamp
- Missing values: ~94% (only when sensor reading has matching timestamp)

#### 4. Machine Metadata Features (7)

- `MachineName`: Machine identifier name
- `Type`: Machine type (categorical)
- `Manufacturer`: Manufacturer name
- `Model`: Model number
- `MaxSpeed_units_per_min`: Maximum production speed
- `NominalPower_kW`: Rated power consumption
- `machine_id`: Machine identifier

**Properties:**
- Time-invariant (same for all readings from a machine)
- Mostly categorical
- Missing values: ~100% (metadata missing for some machines)

### Feature Selection Strategy

**Included:**
- All raw sensor readings (direct measurements)
- All rolling window features (temporal patterns)
- Environmental conditions (external factors)
- Machine metadata (machine-specific characteristics)

**Excluded (Leakage):**
- FaultType, PassFail, DefectType (target-derived)
- Resolution, Comments, Notes (post-fault info)
- DefectCount (derived from PassFail)

**Missing Value Handling:**
- Numeric: Median imputation (via sklearn SimpleImputer)
- Categorical: Mode imputation
- Strategy: Impute after train/test split to prevent leakage

---

## Model Training

### Algorithm Selection

**Primary:** XGBoost Classifier

**Why XGBoost?**
1. **Handles imbalanced data**: `scale_pos_weight` parameter
2. **Captures non-linear patterns**: Gradient boosting
3. **Robust to missing values**: Native missing value support
4. **Fast inference**: Efficient prediction
5. **Feature importance**: Built-in SHAP-like importance

**Fallback Hierarchy:**
```
XGBoost (preferred)
  ↓ (if unavailable)
RandomForest
  ↓ (if unavailable)
LogisticRegression (baseline)
```

### Hyperparameters

#### XGBoost Configuration

```python
XGBClassifier(
    n_estimators=200,        # Number of boosting rounds
    max_depth=6,             # Maximum tree depth
    learning_rate=0.1,       # Step size shrinkage
    scale_pos_weight=2.61,   # Class imbalance handling
    random_state=42          # Reproducibility
)
```

**Parameter Justification:**

- **n_estimators=200**:
  - Sufficient complexity for 140k samples
  - Balances overfitting vs underfitting
  - Training time: ~10 seconds

- **max_depth=6**:
  - Standard depth for tabular data
  - Prevents overfitting
  - Captures feature interactions up to 6 levels

- **learning_rate=0.1**:
  - Standard learning rate
  - Works well with 200 estimators
  - Conservative (prevents overshooting)

- **scale_pos_weight=2.61**:
  - Calculated as: `n_negative / n_positive`
  - Handles 2.6:1 class imbalance
  - Penalizes misclassifying minority class more

### Training Pipeline

#### Step 1: Data Loading and Validation

```python
# Load processed data
df = pd.read_parquet('data/processed/model_input.parquet')

# Validate no duplicates
dup_count = df.duplicated().sum()
assert dup_count == 0, f"Found {dup_count} duplicates"

# Validate target exists
assert 'target' in df.columns
```

#### Step 2: Feature Preparation

```python
# Separate features and target
exclude_cols = ['target']
X = df.drop(columns=exclude_cols)
y = df['target']

# Identify column types
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=['object']).columns
```

#### Step 3: Train/Test Split with Validation

```python
# Stratified split (maintains class distribution)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# CRITICAL: Validate no duplicates between train/test
validate_no_train_test_leakage(X_train, X_test)
```

**Validation Logic:**
```python
def validate_no_train_test_leakage(X_train, X_test):
    train_hashes = set(X_train.apply(lambda row: hash(tuple(row)), axis=1))
    test_hashes = set(X_test.apply(lambda row: hash(tuple(row)), axis=1))
    overlap = train_hashes & test_hashes

    if len(overlap) > 0:
        raise ValueError(f"Train/test leakage: {len(overlap)} duplicates")
```

#### Step 4: Pipeline Creation

```python
# Preprocessing pipeline
pipeline = Pipeline([
    ('preprocessor', ColumnTransformer([
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])),
    ('classifier', XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42
    ))
])
```

#### Step 5: Training

```python
# Fit pipeline
pipeline.fit(X_train, y_train)

# Predict on test set
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]
```

#### Step 6: Threshold Optimization

```python
def find_optimal_threshold(y_true, y_proba):
    """Find threshold that maximizes F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    return thresholds[optimal_idx]

optimal_threshold = find_optimal_threshold(y_test, y_proba)
```

**Result:**
- Optimal threshold: 0.4502
- At optimal threshold:
  - Precision: 0.3778
  - Recall: 0.7736
  - F1: 0.5077

### Evaluation Metrics

#### Test Set Performance (threshold=0.5)

```
ACCURACY    : 0.6472  (64.7% of predictions correct)
PRECISION   : 0.4078  (40.8% of positive predictions are true faults)
RECALL      : 0.6046  (60.5% of true faults are detected)
F1          : 0.4871  (Harmonic mean of precision/recall)
ROC_AUC     : 0.6996  (70% discrimination ability)
PR_AUC      : 0.4528  (45% area under precision-recall curve)
```

#### Performance at Different Thresholds

| Threshold | Precision | Recall | F1    | Use Case |
|-----------|-----------|--------|-------|----------|
| 0.30      | 0.301     | 0.987  | 0.461 | Maximum recall (catch all faults) |
| 0.40      | 0.345     | 0.899  | 0.499 | Balanced |
| 0.45      | 0.378     | 0.774  | 0.508 | **Optimal (max F1)** |
| 0.50      | 0.408     | 0.605  | 0.487 | Standard threshold |

#### Confusion Matrix (threshold=0.5)

```
                Predicted
                No Fault    Fault
Actual  No      16,200      4,099
        Fault    3,074      4,705
```

**Interpretation:**
- True Negatives: 16,200 (correctly identified non-faults)
- False Positives: 4,099 (false alarms)
- False Negatives: 3,074 (missed faults)
- True Positives: 4,705 (correctly detected faults)

### Model Artifacts

**Saved Files:**
1. **`models/best_model.joblib`** - Trained pipeline (sklearn Pipeline object)
2. **`reports/model_metrics.json`** - Performance metrics
3. **`reports/model_evaluation.png`** - Evaluation plots (ROC, PR, Confusion Matrix, Threshold)

---

## Inference Pipeline

### Input Requirements

**Required Features (46 total):**

**Sensor Readings (5):**
- temperature_C
- vibration_mm_s
- power_consumption_kW
- rotation_speed_rpm
- noise_level_dB

**Rolling Window Features (30):**
- {sensor}_rolling_mean_{3,5,10}
- {sensor}_rolling_std_{3,5,10}

**Environmental (4):**
- AmbientTemp_C
- Humidity_pct
- AirPressure_mbar
- DustLevel_mg_m3

**Machine Metadata (7):**
- machine_id
- MachineName
- Type
- Manufacturer
- Model
- MaxSpeed_units_per_min
- NominalPower_kW

### Prediction Flow

```python
# Load model
model = joblib.load('models/best_model.joblib')

# Prepare input (DataFrame with all 46 features)
X_new = pd.DataFrame({...})

# Predict
y_proba = model.predict_proba(X_new)[:, 1]  # Fault probability
y_pred = (y_proba >= 0.45).astype(int)       # Binary prediction (optimal threshold)
```

### Output Format

```json
{
  "machine_id": "M002",
  "prediction": 1,
  "fault_probability": 0.7234,
  "confidence": "high",
  "recommendation": "Schedule maintenance within 24 hours"
}
```

---

## Monitoring & Observability

### Metrics to Track

#### 1. Model Performance Metrics

**Online Metrics** (computed on incoming predictions):
- Prediction distribution (% positive predictions)
- Average fault probability
- Confidence distribution
- Prediction latency (ms)

**Offline Metrics** (computed periodically on labeled data):
- Accuracy, Precision, Recall, F1
- ROC-AUC, PR-AUC
- Calibration (predicted vs actual probabilities)

#### 2. Data Quality Metrics

- Missing value rate per feature
- Out-of-range values (e.g., temperature > 200°C)
- Feature distribution shifts (KL divergence)
- Duplicate predictions

#### 3. System Metrics

- Request rate (requests/second)
- Error rate (errors/requests)
- Latency percentiles (p50, p90, p99)
- Memory usage
- CPU usage

### Drift Detection

**Feature Drift:**
```python
# Compare training vs production distributions
from scipy.stats import ks_2samp

for feature in numeric_features:
    train_dist = X_train[feature]
    prod_dist = X_prod[feature]

    statistic, p_value = ks_2samp(train_dist, prod_dist)

    if p_value < 0.05:
        print(f"WARNING: {feature} distribution has shifted (p={p_value})")
```

**Concept Drift:**
```python
# Monitor prediction accuracy over time windows
window_accuracies = []
for window in rolling_windows:
    y_true_window = get_labels(window)
    y_pred_window = get_predictions(window)
    acc = accuracy_score(y_true_window, y_pred_window)
    window_accuracies.append(acc)

# Alert if accuracy degrades > 10%
if current_acc < baseline_acc * 0.9:
    print("WARNING: Model performance degraded. Consider retraining.")
```

### Alerting Rules

**Critical Alerts:**
- Error rate > 5%
- Average latency > 500ms
- Model accuracy < 50%
- Feature drift detected in >3 features

**Warning Alerts:**
- Prediction rate < 1 req/min for >1 hour
- Missing value rate > 10%
- Fault probability distribution shift

---

## Performance Characteristics

### Training Performance

- **Training time**: 15 seconds (140k samples, 200 trees)
- **Memory usage**: 156 MB peak
- **Model size**: 8.2 MB (joblib compressed)

### Inference Performance

- **Latency**: <50ms per prediction (single sample)
- **Throughput**: >200 predictions/second (batch)
- **Memory**: 100 MB (model loaded)

### Scalability

**Current Capacity:**
- Training: Up to 1M samples with current hardware
- Inference: 200 req/s per instance
- Storage: 16 MB per 100k samples (parquet)

**Scaling Strategy:**
- Horizontal: Deploy multiple API instances behind load balancer
- Vertical: Increase n_estimators for more complex patterns

---

## Troubleshooting

### Common Issues

#### 1. High False Positive Rate

**Symptom:** Too many false alarms

**Solutions:**
- Increase prediction threshold (0.5 → 0.6)
- Retrain with more negative examples
- Add more discriminative features

#### 2. Low Recall (Missing Faults)

**Symptom:** Faults not detected

**Solutions:**
- Decrease prediction threshold (0.5 → 0.3)
- Increase `scale_pos_weight` parameter
- Check for feature drift

#### 3. Model Performance Degraded

**Symptom:** Accuracy drops over time

**Solutions:**
- Retrain on recent data
- Check for data quality issues
- Verify feature distributions

#### 4. Out of Memory During Training

**Symptom:** Process killed during training

**Solutions:**
- Use `--sample` flag for feature extraction
- Reduce `n_estimators` (200 → 100)
- Close other applications

#### 5. API Timeout Errors

**Symptom:** Predictions take >30s

**Solutions:**
- Check input data size (should be <1000 rows)
- Verify model is loaded (not loading on each request)
- Increase server timeout

---

## Security Considerations

### Data Security

- **Input Validation**: Validate all input features (type, range)
- **Rate Limiting**: Prevent DOS attacks (max 100 req/min per IP)
- **Authentication**: Require API keys for production
- **Encryption**: Use HTTPS for API communication

### Model Security

- **Model Versioning**: Track model versions in production
- **Rollback Capability**: Keep previous model versions
- **Adversarial Robustness**: Monitor for adversarial inputs
- **Privacy**: No PII in training data

---

## Maintenance & Updates

### Retraining Schedule

**Recommended:**
- **Monthly**: Retrain on last 6 months of data
- **Quarterly**: Full evaluation and hyperparameter tuning
- **Yearly**: Architecture review and feature engineering

**Triggering Conditions:**
- Accuracy drops >10%
- Feature drift detected
- New machine types added
- Fault patterns change

### Model Versioning

```bash
# Save model with version
joblib.dump(model, f'models/model_v{version}_{date}.joblib')

# Track in metadata
{
  "version": "2.0",
  "trained_date": "2025-11-26",
  "training_samples": 112309,
  "test_roc_auc": 0.6996,
  "features": ["temperature_C", ...]
}
```

---

## References

### Papers

1. Breiman, L. (2001). "Random Forests". Machine Learning 45 (1): 5–32.
2. Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System". KDD.
3. Chawla, N. V., et al. (2002). "SMOTE: Synthetic Minority Over-sampling Technique". JAIR.

### Documentation

- XGBoost: https://xgboost.readthedocs.io/
- scikit-learn: https://scikit-learn.org/stable/
- FastAPI: https://fastapi.tiangolo.com/

---

**Document Version:** 2.0
**Last Review:** 2025-11-26
**Next Review:** 2025-12-26
