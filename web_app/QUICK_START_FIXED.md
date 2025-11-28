# Quick Start - Fixed Prediction Pipeline

**Version:** 3.0 (Fixed)
**Date:** 2025-11-27

---

## ⚡ Quick Start

### 1. Ensure Raw Data Exists

```bash
# Check that sensor telemetry data exists
ls data/raw/sensor_telemetry.csv
```

If missing, you need historical sensor data for rolling window computation.

### 2. Start Web Application

```bash
cd web_app
./run.sh
```

Or manually:
```bash
python web_app/app.py
```

### 3. Make Predictions

#### Via Web Interface

1. Open: http://localhost:5000
2. Click "Make Prediction"
3. Fill in:
   - **Machine ID**: M002 (or any machine with historical data)
   - **Temperature**: 75.2
   - **Vibration**: 2.8
   - **Power**: 27.5
   - **Rotation Speed**: 350.0
   - **Noise Level**: 82.0
4. Click "Predict"

#### Via API (curl)

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "machine_id": "M002",
    "features": {
      "temperature_C": 75.2,
      "vibration_mm_s": 2.8,
      "power_consumption_kW": 27.5,
      "rotation_speed_rpm": 350.0,
      "noise_level_dB": 82.0
    }
  }'
```

#### Via Python

```python
import requests

response = requests.post(
    "http://localhost:5000/api/predict",
    json={
        "machine_id": "M002",
        "features": {
            "temperature_C": 75.2,
            "vibration_mm_s": 2.8,
            "power_consumption_kW": 27.5,
            "rotation_speed_rpm": 350.0,
            "noise_level_dB": 82.0
        }
    }
)

result = response.json()
print(f"Prediction: {result['prediction_label']}")
print(f"Probability: {result['probability']:.4f}")
```

---

## 🔧 What Changed

### Before (Broken)

```json
{
  "features": {
    "temperature_C": 75.2,
    ...
  }
}
```

❌ **Error:** Missing 40 engineered features (rolling means/stds, metadata)

### After (Fixed)

```json
{
  "machine_id": "M002",
  "features": {
    "temperature_C": 75.2,
    ...
  }
}
```

✅ **Works:** Backend automatically:
1. Loads historical sensor data for M002
2. Computes rolling means/stds (windows 3/5/10)
3. Merges environmental and machine metadata
4. Generates complete 46-feature set
5. Makes prediction

---

## 📊 Required Input

### Minimum Required Fields

```json
{
  "machine_id": "M002",           // REQUIRED: Machine to predict for
  "features": {                   // REQUIRED: Current sensor readings
    "temperature_C": 75.2,        // REQUIRED
    "vibration_mm_s": 2.8,        // REQUIRED
    "power_consumption_kW": 27.5, // REQUIRED
    "rotation_speed_rpm": 350.0,  // REQUIRED
    "noise_level_dB": 82.0        // REQUIRED
  },
  "threshold": 0.45               // OPTIONAL: Default 0.45
}
```

---

## 🧪 Testing

### Test Feature Engineering

```bash
python3 -c "
from web_app.feature_engineering import build_features_for_prediction

features = build_features_for_prediction(
    machine_id='M002',
    current_readings={
        'temperature_C': 75.2,
        'vibration_mm_s': 2.8,
        'power_consumption_kW': 27.5,
        'rotation_speed_rpm': 350.0,
        'noise_level_dB': 82.0
    }
)

print(f'✓ Generated {features.shape[1]} features')
"
```

Expected output: `✓ Generated 46 features`

### Test Complete Pipeline

```bash
curl http://localhost:5000/api/predict/dummy
```

Should return a successful prediction with dummy data.

### Debug Feature Engineering

```bash
curl -X POST http://localhost:5000/api/predict/test-features \
  -H "Content-Type: application/json" \
  -d '{
    "machine_id": "M002",
    "features": {
      "temperature_C": 75.2,
      "vibration_mm_s": 2.8,
      "power_consumption_kW": 27.5,
      "rotation_speed_rpm": 350.0,
      "noise_level_dB": 82.0
    }
  }'
```

Returns all 46 engineered features for inspection.

---

## ⚠️ Common Issues

### 1. "Raw data not found"

**Problem:** Missing `data/raw/sensor_telemetry.csv`

**Solution:**
```bash
ls data/raw/sensor_telemetry.csv
# If missing, you need historical sensor data
```

### 2. "No historical data found for machine"

**Problem:** Machine ID not in historical data

**Solution:**
```bash
# Check available machines
python3 -c "import pandas as pd; print(pd.read_csv('data/raw/sensor_telemetry.csv')['MachineID'].unique())"

# Use one of the listed machines
```

### 3. "Feature validation failed"

**Problem:** Generated features don't match model

**Solution:**
```bash
# Check model expected features
python3 -c "import joblib; model = joblib.load('models/best_model.joblib'); print(list(model.feature_names_in_))"

# Debug feature generation
curl -X POST http://localhost:5000/api/predict/test-features ...
```

---

## 📚 Documentation

- **Complete Guide:** `web_app/PREDICTION_PIPELINE_FIX.md`
- **Web App README:** `web_app/README_WEB_APP.md`
- **API Documentation:** Check `/api/predict` endpoint docstrings

---

## 🎯 Key Points

1. **machine_id is now required** - Needed to load historical data
2. **Historical data is required** - Stored in `data/raw/sensor_telemetry.csv`
3. **46 features are auto-generated** - Rolling windows, environmental, metadata
4. **Matches training exactly** - Same feature engineering pipeline

---

**Status:** ✅ Fixed and Working
**Version:** 3.0
**Date:** 2025-11-27
