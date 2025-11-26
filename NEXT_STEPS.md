# Next Steps for Predictive Maintenance Model

**Last Updated:** 2025-11-26
**Status:** ✅ All leakage eliminated, pipeline optimized

---

## ✅ Completed Work

### Phase 1: Label Leakage Investigation & Fix
- ✅ Identified FaultType, PassFail, DefectType, Resolution, etc. as leakage sources
- ✅ Redesigned feature extraction pipeline with anti-leakage controls
- ✅ Memory-optimized processing (67.9% reduction, runs in 341 MB)
- ✅ Added validation notebook for ongoing leakage detection
- ✅ Metrics now realistic (0.61 ROC-AUC vs previous 1.0)

### Phase 2: DefectCount Investigation
- ✅ Investigated DefectCount feature (flagged as suspicious)
- ✅ **Found:** Perfect correlation with PassFail (threshold rule at 5)
- ✅ **Removed:** DefectCount from LEAKAGE_COLUMNS
- ✅ Regenerated processed dataset (110 features, down from 111)
- ✅ Retrained model with clean features

---

## Current Model Performance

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

**Interpretation:**
- ✅ No more perfect 1.0 metrics (leakage eliminated)
- ✅ ROC-AUC 0.61 shows predictive power (> 0.5 random)
- ✅ Recall 64% captures majority of failures
- ⚠️ Low precision (2.9%) due to severe class imbalance (97.3% no fault)

---

## Recommended Improvements

### 1. Address Class Imbalance

**Problem:** 97.3% no fault, 2.7% fault

**Solutions:**
```python
# A) Use SMOTE for synthetic oversampling
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# B) Adjust decision threshold
# Current: predict 1 if prob > 0.5
# Better: predict 1 if prob > 0.1 (optimize for recall)

# C) Use class_weight (already implemented)
# LogisticRegression(class_weight='balanced')  # ✓ Already in use
```

### 2. Try Advanced Models

Current: Logistic Regression (baseline)

**Try:**
```python
# Random Forest (handles non-linearity)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)

# XGBoost (often best for tabular data)
from xgboost import XGBClassifier
model = XGBClassifier(
    scale_pos_weight=(len(y_train) - y_train.sum()) / y_train.sum(),
    random_state=42
)

# LightGBM (fast, memory-efficient)
from lightgbm import LGBMClassifier
model = LGBMClassifier(
    class_weight='balanced',
    random_state=42
)
```

### 3. Feature Engineering

**Add domain-specific features:**

```python
# Time-based features
df['hour'] = df['Timestamp'].dt.hour
df['day_of_week'] = df['Timestamp'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6])

# Sensor delta features (rate of change)
df['temp_delta'] = df.groupby('MachineID')['temperature_C'].diff()
df['vibration_delta'] = df.groupby('MachineID')['vibration_mm_s'].diff()

# Time since last maintenance
df['days_since_maintenance'] = (df['Timestamp'] - df['last_maintenance']).dt.days

# Operating hours
df['cumulative_hours'] = df.groupby('MachineID')['Duration_minutes'].cumsum() / 60

# Anomaly scores
from sklearn.ensemble import IsolationForest
iso = IsolationForest()
df['anomaly_score'] = iso.fit_predict(df[sensor_cols])
```

### 4. Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

# For current LogisticRegression
param_grid = {
    'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga']
}

# For RandomForest
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)
```

### 5. Optimize Threshold for Recall

**Problem:** Default threshold (0.5) optimizes for accuracy, not recall

```python
from sklearn.metrics import precision_recall_curve

# Get probabilities
y_proba = model.predict_proba(X_test)[:, 1]

# Find optimal threshold
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

# Option A: Maximize F1
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]

# Option B: Fix recall at 80%, optimize precision
target_recall = 0.8
idx = np.argmin(np.abs(recalls - target_recall))
optimal_threshold = thresholds[idx]

# Use optimal threshold
y_pred_optimized = (y_proba >= optimal_threshold).astype(int)
```

---

## Commands to Run

### Current Pipeline (Already Set Up)

```bash
# 1. Extract features (no leakage, memory-efficient)
python scripts/extract_features.py

# 2. Validate data quality
jupyter notebook notebooks/04_data_validation.ipynb

# 3. Train model
python scripts/train_model.py

# 4. Make predictions
python -m src.predict --csv test_data.csv --out predictions.csv
```

### Testing Mode (Fast)

```bash
# Use sample data for quick iteration
python scripts/extract_features.py --sample 10000
python scripts/train_model.py
```

---

## Validation Checklist

Before deploying any model improvements:

- [ ] Run validation notebook (`notebooks/04_data_validation.ipynb`)
- [ ] Verify shuffled label test shows ~50% accuracy
- [ ] Check no train/test sample overlap
- [ ] Ensure no features with >0.9 correlation to target
- [ ] Confirm metrics are realistic (not 1.0 everywhere)
- [ ] Test on held-out validation set
- [ ] Document any new features added

---

## Files to Modify for Improvements

### To change model type:
- `scripts/train_model.py` - line 183-188 (build_pipeline function)

### To add features:
- `scripts/extract_features.py` - line 496-505 (sensor_cols list)
- `scripts/extract_features.py` - line 343-438 (create_rolling_features function)

### To adjust class weights:
- `scripts/train_model.py` - line 183 (class_weight parameter)

### To tune hyperparameters:
- `scripts/train_model.py` - line 183-188 (model parameters)

---

## Monitoring & Alerts

### Red Flags (Indicates Possible Issues)

- ⚠️ Accuracy > 0.95 on test set → Suspect leakage
- ⚠️ All metrics near 1.0 → Leakage confirmed
- ⚠️ Shuffled label test > 60% accuracy → Leakage present
- ⚠️ Training accuracy >> test accuracy → Overfitting
- ⚠️ Metrics degrade over time → Model drift, needs retraining

---

## Documentation

- **Leakage fix details:** `LEAKAGE_FIX_REPORT.md`
- **DefectCount investigation:** `DEFECTCOUNT_INVESTIGATION.md`
- **Project overview:** `README.md`
- **Phase 1 summary:** `reports/phase1_summary.md`

---

## Questions?

**Common issues:**

1. **Out of memory error?**
   - Use: `python scripts/extract_features.py --sample 50000`
   - Reduce sample size or use chunked processing

2. **Model training too slow?**
   - Use smaller models first (LogisticRegression, DecisionTree)
   - Reduce feature count (remove low-importance features)
   - Use `n_jobs=-1` for parallel processing

3. **Poor precision (many false positives)?**
   - Adjust decision threshold
   - Use SMOTE for balanced training
   - Try ensemble methods (RandomForest, XGBoost)

4. **Poor recall (missing failures)?**
   - Lower decision threshold
   - Use higher `class_weight` for positive class
   - Add more relevant features

---

**Last Updated:** 2025-11-26
**Status:** ✅ Ready for Model Improvement Phase
