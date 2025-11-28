# Model Card: Predictive Maintenance Fault Classifier

**Model Version:** 2.0
**Release Date:** 2025-11-26
**Model Type:** XGBoost Binary Classifier
**License:** Internal Use Only

---

## Model Details

### Overview

This machine learning model predicts equipment failures 24 hours in advance using sensor telemetry, environmental conditions, and machine metadata. The model is designed for industrial predictive maintenance applications to enable proactive scheduling and minimize downtime.

### Model Architecture

- **Algorithm:** XGBoost (Gradient Boosted Trees)
- **Framework:** XGBoost 2.0+ with scikit-learn 1.3+ pipeline
- **Model Type:** Binary Classification
- **Number of Estimators:** 200 trees
- **Maximum Tree Depth:** 6
- **Learning Rate:** 0.1
- **Class Imbalance Handling:** scale_pos_weight=2.61

### Preprocessing Pipeline

```
Input Features (46)
    │
    ▼
┌──────────────────────┐
│ Numeric Imputation   │  ← Median strategy
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Standard Scaling     │  ← Zero mean, unit variance
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ XGBoost Classifier   │  ← 200 trees, depth=6
└──────┬───────────────┘
       │
       ▼
   Prediction
```

### Model Metadata

| Attribute | Value |
|-----------|-------|
| Input Features | 46 |
| Output Classes | 2 (No Fault=0, Fault=1) |
| Training Samples | 112,309 |
| Validation Samples | 28,078 |
| Model Size | 8.2 MB (joblib compressed) |
| Inference Latency | <50ms per sample |
| Training Time | ~15 seconds |

---

## Intended Use

### Primary Use Cases

1. **Proactive Maintenance Scheduling**
   - Predict equipment failures 24 hours in advance
   - Schedule maintenance during planned downtime
   - Reduce unplanned outages

2. **Real-Time Monitoring**
   - Continuous monitoring of equipment health
   - Alert operators to deteriorating conditions
   - Track fault probability trends

3. **Resource Optimization**
   - Optimize maintenance crew allocation
   - Reduce unnecessary preventive maintenance
   - Minimize spare parts inventory costs

### Intended Users

- **Maintenance Engineers:** Schedule preventive maintenance
- **Plant Operators:** Monitor equipment health in real-time
- **Production Planners:** Optimize production schedules
- **Data Scientists:** Analyze failure patterns and improve predictions

### Out-of-Scope Use Cases

❌ **NOT Intended For:**

1. **Safety-Critical Systems:**
   - Do not use as the sole safety system
   - Always maintain redundant safety mechanisms
   - Model predictions should trigger inspections, not shutdowns

2. **Root Cause Diagnosis:**
   - Model predicts "fault/no fault" but not fault type
   - Does not identify specific failed components
   - Requires expert diagnosis after prediction

3. **New Machine Types:**
   - Model trained on 8 specific machine types (M001-M008)
   - May not generalize to different equipment
   - Requires retraining for new machine types

4. **Real-Time Control:**
   - Not designed for millisecond-level control systems
   - Intended for 24-hour advance warnings
   - Should not directly control machine operations

---

## Training Data

### Data Sources

The model was trained on sensor telemetry and operational data from 8 industrial machines over a 12-month period (2023-2024).

#### Source Datasets

| Dataset | Records | Time Span | Update Frequency |
|---------|---------|-----------|------------------|
| Sensor Telemetry | 150,000 | 2023-2024 | Every 30 minutes |
| Environmental Conditions | 15,838 | 2023-2024 | Hourly |
| Fault Stop Logs | 7,300 | 2024 | Event-driven |
| Machine Metadata | 8 | Static | One-time |

#### Data Collection

- **Sensors:** Temperature, vibration, power, rotation speed, noise
- **Environment:** Ambient temperature, humidity, air pressure, dust
- **Machines:** 8 machines (types: conveyors, presses, pumps, motors)
- **Geography:** Single facility (location not disclosed)

### Training Dataset Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 140,387 |
| Training Samples (80%) | 112,309 |
| Test Samples (20%) | 28,078 |
| Features | 46 |
| Class Distribution | 72.3% No Fault, 27.7% Fault |
| Time Period | 2023-03-03 to 2024-11-26 |

### Target Variable Definition

**Target Creation:** Time-window approach
- Sensor readings within **24 hours before a fault** → `target=1` (Fault)
- All other sensor readings → `target=0` (No Fault)

**Rationale:** This creates a realistic predictive maintenance problem where the model learns sensor patterns that precede failures, enabling 24-hour advance warnings.

### Feature Engineering

#### Raw Sensor Features (5)
- `temperature_C`: Machine temperature (°C)
- `vibration_mm_s`: Vibration amplitude (mm/s)
- `power_consumption_kW`: Power consumption (kW)
- `rotation_speed_rpm`: Rotation speed (RPM)
- `noise_level_dB`: Noise level (dB)

#### Rolling Window Features (30)
- Moving averages and standard deviations
- Windows: 3, 5, 10 time periods (1.5h, 2.5h, 5h)
- Captures temporal trends and instability patterns

#### Environmental Features (4)
- `AmbientTemp_C`: Ambient temperature (°C)
- `Humidity_pct`: Relative humidity (%)
- `AirPressure_mbar`: Air pressure (mbar)
- `DustLevel_mg_m3`: Dust concentration (mg/m³)

#### Machine Metadata (7)
- Machine ID, name, type, manufacturer, model
- Maximum speed, nominal power

### Data Preprocessing

#### Anti-Leakage Measures

**Removed Columns (Leakage Risk):**
- FaultType: Derived from target
- PassFail: Equivalent to target
- DefectType: Post-fault information
- DefectCount: Derived from PassFail
- Resolution: Post-fault action
- Comments, Notes: May contain fault descriptions
- timestamp: Prevents temporal overfitting

**Validation:**
- ✅ No duplicate samples between train/test sets
- ✅ Shuffled label test passed (no leakage)
- ✅ No features with >0.9 correlation to target

#### Missing Value Handling

- **Numeric Features:** Median imputation
- **Categorical Features:** Mode imputation
- **Missing Rates:**
  - Sensor features: <1%
  - Environmental features: ~94% (only when timestamps align)
  - Machine metadata: ~100% (missing for some machines)

#### Data Quality

- **Duplicates:** 280 removed from raw data, 0 in final dataset
- **Outliers:** Retained (XGBoost robust to outliers)
- **Class Imbalance:** 2.6:1 ratio (handled via scale_pos_weight)

---

## Performance

### Test Set Metrics (Threshold=0.5)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Accuracy** | 0.6472 | 64.7% of predictions are correct |
| **Precision** | 0.4078 | 40.8% of fault predictions are true faults |
| **Recall** | 0.6046 | 60.5% of actual faults are detected |
| **F1 Score** | 0.4871 | Harmonic mean of precision/recall |
| **ROC-AUC** | 0.6996 | Good discrimination (0.7 = good, 1.0 = perfect) |
| **PR-AUC** | 0.4528 | Area under precision-recall curve |

### Optimal Threshold Analysis

| Threshold | Precision | Recall | F1 Score | Use Case |
|-----------|-----------|--------|----------|----------|
| **0.30** | 0.301 | 0.987 | 0.461 | Maximum recall (catch all faults) |
| **0.40** | 0.345 | 0.899 | 0.499 | Balanced approach |
| **0.45** ⭐ | 0.378 | 0.774 | 0.508 | **Optimal (maximizes F1)** |
| **0.50** | 0.408 | 0.605 | 0.487 | Standard threshold |
| **0.60** | 0.512 | 0.398 | 0.448 | Higher precision |

**Recommended Threshold:** 0.45 (maximizes F1 score)

### Confusion Matrix (Threshold=0.5)

```
                    Predicted
                No Fault    Fault      Total
Actual  No      16,200      4,099     20,299
        Fault    3,074      4,705      7,779
        Total   19,274      8,804     28,078
```

**Interpretation:**
- **True Negatives (16,200):** Correctly identified healthy equipment
- **False Positives (4,099):** False alarms (20.2% of non-faults)
- **False Negatives (3,074):** Missed faults (39.5% of faults)
- **True Positives (4,705):** Correctly detected faults (60.5% of faults)

### Performance by Machine Type

*(Performance may vary by machine type - evaluation recommended)*

### Comparison to Baseline

| Metric | Baseline (LogReg) | Current (XGBoost) | Improvement |
|--------|-------------------|-------------------|-------------|
| Accuracy | 0.4086 | 0.6472 | +58.4% |
| Precision | 0.0290 | 0.4078 | +1304.2% |
| Recall | 0.6432 | 0.6046 | -6.0% |
| F1 Score | 0.0556 | 0.4871 | +776.4% |
| ROC-AUC | 0.6080 | 0.6996 | +15.1% |
| PR-AUC | 0.1017 | 0.4528 | +345.1% |

---

## Limitations

### Known Limitations

1. **24-Hour Warning Window Only**
   - Model predicts faults 0-24 hours in advance
   - Cannot provide longer lead times
   - May not detect sudden, catastrophic failures

2. **Machine Type Specificity**
   - Trained on 8 specific machines (M001-M008)
   - May not generalize to different equipment types
   - Requires retraining for new machines

3. **Environmental Dependencies**
   - Performance may degrade in extreme environmental conditions
   - Trained on single facility's environment
   - May not generalize to different climates/locations

4. **Data Quality Requirements**
   - Requires high-quality sensor data (30-min frequency)
   - Missing sensor data degrades performance
   - Relies on properly calibrated sensors

5. **False Positive Rate**
   - At optimal threshold: 20.2% false positive rate
   - May lead to unnecessary maintenance checks
   - Balance between false alarms and missed faults

6. **Missing Fault Detection**
   - At optimal threshold: 39.5% of faults missed
   - Lower threshold increases recall but more false alarms
   - Trade-off between recall and precision

7. **No Root Cause Analysis**
   - Predicts "fault" vs "no fault" only
   - Does not identify specific failure modes
   - Requires expert diagnosis after alert

8. **Temporal Distribution Shift**
   - Trained on 2023-2024 data
   - May degrade if machine behavior changes
   - Requires periodic retraining

---

## Ethical Considerations

### Potential Biases

1. **Machine Type Bias**
   - 8 machines in training data may not represent all equipment
   - Some machine types may have better predictions than others
   - **Mitigation:** Evaluate performance per machine type

2. **Temporal Bias**
   - Training data from specific time period
   - Seasonal patterns may not generalize
   - **Mitigation:** Retrain quarterly with recent data

3. **Severity Bias**
   - All faults treated equally (binary target)
   - Minor and major faults not distinguished
   - **Mitigation:** Consider severity-weighted targets in future

4. **Operational Bias**
   - Trained on data from single facility
   - May not generalize to different operating conditions
   - **Mitigation:** Collect data from multiple sites

### Fairness Considerations

- **No Protected Attributes:** Model does not use operator demographics
- **Equal Treatment:** All machines evaluated with same model
- **Transparency:** Predictions are explainable via feature importance

### Environmental Impact

- **Training:** ~15 seconds on CPU (minimal energy)
- **Inference:** <50ms per prediction (efficient)
- **Carbon Footprint:** Negligible compared to unplanned downtime costs

### Societal Impact

**Positive:**
- Reduces unplanned downtime and equipment damage
- Improves worker safety by preventing catastrophic failures
- Optimizes maintenance resources

**Negative:**
- False alarms may lead to wasted maintenance efforts
- Over-reliance on model may reduce operator vigilance
- Job displacement concerns if automation increases

**Mitigation:**
- Use model as decision support, not replacement for human judgment
- Maintain operator training and situational awareness
- Focus on augmenting human capabilities, not replacing them

---

## Usage

### Input Requirements

**Required Features (46 total):**

```json
{
  "temperature_C": 75.2,
  "vibration_mm_s": 2.8,
  "power_consumption_kW": 27.5,
  "rotation_speed_rpm": 350.0,
  "noise_level_dB": 82.0,
  "temperature_C_rolling_mean_3": 74.8,
  "temperature_C_rolling_std_3": 1.2,
  ...  // 40 more features
}
```

### Output Format

```json
{
  "prediction": 1,
  "fault_probability": 0.7234,
  "confidence": "high",
  "recommendation": "Schedule maintenance within 24 hours"
}
```

### Interpretation Guidelines

#### Probability Ranges

| Probability | Risk Level | Recommended Action |
|-------------|------------|-------------------|
| 0.0 - 0.3 | Low | Continue normal operations |
| 0.3 - 0.5 | Medium | Increase monitoring frequency |
| 0.5 - 0.7 | High | Schedule maintenance within 48h |
| 0.7 - 1.0 | Critical | Schedule maintenance within 24h |

#### Confidence Levels

- **High (p > 0.7):** Strong signal, high confidence in prediction
- **Medium (0.4 < p < 0.7):** Moderate signal, consider additional inspection
- **Low (p < 0.4):** Weak signal, continue monitoring

### Deployment Recommendations

1. **Start Conservatively:**
   - Use low threshold (0.3) initially to maximize recall
   - Accept higher false positive rate during pilot phase
   - Gradually increase threshold as confidence grows

2. **Combine with Expert Judgment:**
   - Model predictions trigger inspections, not automatic actions
   - Maintenance experts make final decisions
   - Use predictions as one input among many

3. **Monitor Performance:**
   - Track false positive and false negative rates
   - Collect feedback from maintenance teams
   - Retrain monthly with new data

4. **Calibrate by Machine:**
   - Different machines may need different thresholds
   - Evaluate performance per machine type
   - Consider machine-specific models if performance varies widely

---

## Maintenance & Updates

### Retraining Schedule

**Recommended:**
- **Monthly:** Retrain with last 6 months of data
- **Quarterly:** Full evaluation and hyperparameter tuning
- **Yearly:** Architecture review and feature engineering

**Triggering Conditions:**
- Accuracy drops > 10%
- Feature distribution shift detected
- New machine types added
- Major operational changes

### Model Versioning

```
models/
├── best_model.joblib              ← Current production model
├── model_v2.0_20251126.joblib     ← Versioned with date
└── model_metadata.json            ← Version tracking
```

### Performance Monitoring

**Key Metrics to Track:**
- Prediction distribution (% positive predictions)
- Average fault probability
- False positive rate (if labels available)
- False negative rate (if labels available)
- Feature distribution shifts
- Prediction latency

---

## Model Card Contact

**Model Owners:** Data Science Team
**Contact:** [Internal Contact]
**Last Updated:** 2025-11-26
**Next Review:** 2025-12-26

---

## Citations

### Model Development

- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.

### Predictive Maintenance

- Susto, G. A., et al. (2015). Machine Learning for Predictive Maintenance: A Multiple Classifier Approach. IEEE Transactions on Industrial Informatics.
- Carvalho, T. P., et al. (2019). A systematic literature review of machine learning methods applied to predictive maintenance. Computers & Industrial Engineering.

---

## Glossary

- **Precision:** Proportion of positive predictions that are actually positive
- **Recall:** Proportion of actual positives that are correctly predicted
- **F1 Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under the receiver operating characteristic curve
- **PR-AUC:** Area under the precision-recall curve
- **Threshold:** Probability cutoff for binary classification
- **False Positive:** Predicted fault when no fault occurred (false alarm)
- **False Negative:** Missed fault (failed to predict actual fault)
- **True Positive:** Correctly predicted fault
- **True Negative:** Correctly predicted no fault

---

## Appendix: Feature Importance

**Top 10 Most Important Features** (from previous XGBoost model):

1. DustLevel_mg_m3 (55.4%)
2. temperature_C_rolling_std_10 (8.2%)
3. vibration_mm_s_rolling_mean_5 (7.1%)
4. power_consumption_kW (5.3%)
5. rotation_speed_rpm_rolling_std_3 (4.8%)
6. AmbientTemp_C (3.9%)
7. temperature_C (3.2%)
8. noise_level_dB_rolling_mean_10 (2.8%)
9. vibration_mm_s (2.4%)
10. Humidity_pct (2.1%)

**Interpretation:** Environmental conditions (especially dust level) and temporal patterns (rolling statistics) are most predictive of failures.

---

**Model Card Version:** 2.0
**Document Status:** Final
**Compliance:** Internal Use Only
