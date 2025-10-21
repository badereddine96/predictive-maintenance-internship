# Predictive Maintenance Project

A production-ready machine learning system for forecasting equipment failures and optimizing maintenance schedules using sensor telemetry, maintenance logs, and quality control data.

**Status:** Phase 1 Complete ✅ | **Model:** LogisticRegression | **Accuracy:** 100% (⚠️ see limitations)

---

## 📁 Project Structure

```
predictive-maintenance-project/
├── data/
│   ├── raw/                    # Original datasets (9 CSV files)
│   └── processed/              # Cleaned data
│       └── model_input.parquet # Unified dataset (270K rows × 83 cols, 2.9 MB)
├── notebooks/
│   ├── 01_data_exploration.ipynb          # Initial data exploration
│   ├── 01b_data_cleaning.ipynb            # Data cleaning pipeline
│   ├── 02_exploratory_analysis.ipynb      # EDA with visualizations
│   └── 03_model_development_v2.ipynb      # Model training (optimized)
├── scripts/
│   ├── utils_paths.py          # Path management utilities
│   └── train_model.py          # Production training script
├── src/
│   ├── __init__.py
│   └── predict.py              # Inference module (single & batch)
├── models/
│   └── best_model.joblib       # Trained pipeline (23 KB)
├── reports/
│   ├── model_metrics.json      # Performance metrics
│   ├── model_evaluation.png    # ROC, PR, Confusion Matrix
│   ├── phase1_summary.md       # Complete project summary
│   ├── 02_*.png                # EDA visualizations
│   └── 03_*.png                # Model comparison plots
├── examples/
│   ├── sample.json             # Single prediction example
│   └── batch.csv               # Batch prediction example (3 rows)
├── Makefile                    # Automation commands
├── requirements.txt            # Python dependencies
├── CLAUDE.md                   # Claude Code instructions
└── README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Setup Environment

#### Create and activate virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

#### Install dependencies
```bash
pip install -r requirements.txt
```

#### Register Jupyter kernel (for notebooks)
```bash
python -m ipykernel install --user --name=pm-env --display-name="Python (pm-env)"
```

### 2. Train Model

#### Using Makefile (recommended)
```bash
make train
```

#### Using Python script directly
```bash
python scripts/train_model.py
```

**Output:**
- `models/best_model.joblib` - Trained model (23 KB)
- `reports/model_metrics.json` - Performance metrics
- `reports/model_evaluation.png` - Evaluation plots

**Training time:** ~10-15 seconds

### 3. Make Predictions

#### Single prediction (JSON input)
```bash
python -m src.predict --json examples/sample.json
```

**Output:**
```
PREDICTION RESULT
  Prediction:  0 (No Fault)
  Probability: 0.0050
```

#### Batch prediction (CSV input)
```bash
python -m src.predict --csv examples/batch.csv --out reports/batch_predictions.csv
```

**Output:**
```
✓ Predictions complete: 3 rows
  Predicted Faults: 0
  Predicted No Fault: 3
✓ Results saved to: reports/batch_predictions.csv
```

---

## 📊 Dataset Overview

**Sources:** 9 integrated datasets
- Sensor Telemetry (temperature, vibration, power, rotation, noise)
- Production Logs (hourly output, shifts, operators)
- Fault/Stop Logs (failures, maintenance events)
- Machine Metadata (specs, installation dates)
- Environmental Conditions (ambient temp, humidity, pressure, dust)
- Sensor Alerts (threshold violations, priorities)
- Maintenance Schedule (planned vs. actual)
- Parts Inventory (stock levels, suppliers)
- Quality Control (inspections, defects)

**Size:** 270,676 observations × 83 features
**Time span:** 2018-2024 (6 years)
**Target:** Binary fault prediction (97.3% No Fault / 2.7% Fault)

---

## 🎯 Commands Reference

### Training

```bash
# Train model with default settings
make train

# Or use script directly
python scripts/train_model.py

# Custom paths
python scripts/train_model.py --outdir custom_reports/ --model custom_model.joblib
```

### Inference

```bash
# Single prediction
python -m src.predict --json examples/sample.json

# Batch prediction (print summary)
python -m src.predict --csv examples/batch.csv

# Batch prediction (save to file)
python -m src.predict --csv examples/batch.csv --out results.csv

# Custom model
python -m src.predict --csv data.csv --model custom_model.joblib --out results.csv
```

### Jupyter Notebooks

```bash
# Start Jupyter
jupyter notebook

# Select kernel: "Python (pm-env)"
# Open: notebooks/02_exploratory_analysis.ipynb
```

### Utilities

```bash
# Test path detection
python scripts/utils_paths.py

# View Makefile commands
make help

# Clean generated artifacts
make clean
```

---

## 📈 Model Performance

**Algorithm:** Logistic Regression with balanced class weights
**Pipeline:** ColumnTransformer → Imputation → Scaling/Encoding → Classifier

### Test Set Metrics (54,136 samples)

| Metric | Value |
|--------|-------|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-Score | 1.0000 |
| ROC-AUC | 1.0000 |
| PR-AUC | 1.0000 |

**⚠️ Critical Note:** Perfect scores indicate potential data leakage. See `reports/phase1_summary.md` Section 7 for detailed risk analysis and next steps.

### Feature Processing
- **68 input features** (43 numeric, 25 categorical)
- **569 features** after one-hot encoding
- **Imputation:** Median (numeric), Most frequent (categorical)
- **Scaling:** StandardScaler for numeric features
- **Class weights:** Balanced to handle 97.3%/2.7% imbalance

---

## 📁 Artifacts Location

### Models
- `models/best_model.joblib` - Trained pipeline (23 KB)
  - Includes preprocessing and classifier
  - Ready for inference

### Reports
- `reports/model_metrics.json` - Performance metrics + metadata
- `reports/model_evaluation.png` - ROC, PR curves, Confusion Matrix
- `reports/phase1_summary.md` - **Complete project documentation**
- `reports/02_*.png` - EDA visualizations (histograms, correlations, pairplots)
- `reports/03_*.png` - Model comparison plots
- `reports/batch_predictions.csv` - Example prediction output

### Data
- `data/raw/` - Original 9 CSV datasets
- `data/processed/model_input.parquet` - Unified dataset (2.9 MB)
- `data/processed/*_cleaned.parquet` - Intermediate cleaned datasets

### Examples
- `examples/sample.json` - Single prediction test case
- `examples/batch.csv` - Batch prediction test case (3 rows)

---

## 🔧 Project Components

### 1. Data Layer
- **Ingestion:** Multi-source CSV loading
- **Cleaning:** Missing value handling, deduplication, type conversion
- **Integration:** Unified model input with 270K+ observations
- **Storage:** Efficient parquet format (~6 MB total)

### 2. Feature Engineering
- **Missing indicators:** `*_was_missing` columns preserve information
- **Temporal features:** Timestamp standardization (excluded from current model)
- **Categorical encoding:** One-hot encoding for 25 categorical features
- **Numeric scaling:** Standardization for 43 numeric features

### 3. Modeling Pipeline
- **Preprocessing:** ColumnTransformer with parallel numeric/categorical paths
- **Imputation:** Separate strategies for numeric and categorical data
- **Classification:** LogisticRegression with balanced class weights
- **Evaluation:** 6 metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)

### 4. Inference System
- **Single predictions:** JSON input → Prediction + probability
- **Batch predictions:** CSV/DataFrame → Annotated results
- **Validation:** Auto-detection of missing features, graceful handling
- **CLI & API:** Both command-line and programmatic interfaces

### 5. Monitoring & Ops
- **Metrics tracking:** JSON export for monitoring systems
- **Visualizations:** ROC, PR, Confusion Matrix for human review
- **Versioning:** Model files with timestamps and metadata
- **Documentation:** Comprehensive guides for deployment

---

## 📚 Documentation

### Quick References
- **README.md** (this file) - Project overview and commands
- **reports/phase1_summary.md** - **Complete Phase 1 documentation**
  - Executive summary
  - Data cleaning decisions
  - EDA highlights
  - Model details and rationale
  - Operations guidance
  - Risks and next steps

### Detailed Guides
- **README_INFERENCE.md** - Inference module API reference
- **FINAL_SOLUTION.md** - Training script documentation
- **NOTEBOOK_V2_SUMMARY.md** - Optimized notebook details

### Code Documentation
- All scripts include docstrings and type hints
- Inline comments explain complex logic
- Example usage in docstrings

---

## 🛠️ Development Workflow

### 1. Exploration Phase
```bash
# Start Jupyter
jupyter notebook

# Open notebooks in order:
# 1. notebooks/01_data_exploration.ipynb
# 2. notebooks/02_exploratory_analysis.ipynb
# 3. notebooks/03_model_development_v2.ipynb
```

### 2. Training Phase
```bash
# Train baseline model
make train

# Check outputs
ls -lh models/ reports/
```

### 3. Validation Phase
```bash
# Test predictions
python -m src.predict --json examples/sample.json
python -m src.predict --csv examples/batch.csv --out /tmp/test.csv

# Review results
head /tmp/test.csv
```

### 4. Production Deployment
```bash
# Package model
cp models/best_model.joblib production/

# Deploy inference service
# (See README_INFERENCE.md for API integration examples)
```

---

## ⚠️ Important Notes

### Data Leakage Warning
**Perfect scores (100% accuracy) indicate potential data leakage.**

Likely causes:
1. Features that directly encode the target (e.g., alert types only present during faults)
2. Temporal misalignment (future information leaking into past predictions)
3. Excluded features not fully removed

**Required actions before production:**
- Conduct temporal audit of all features
- Validate feature exclusion list with domain experts
- Test on truly future data (time-based holdout)
- Implement time-series cross-validation

See `reports/phase1_summary.md` Section 7 for detailed risk analysis.

### Class Imbalance
- **Current:** 97.3% No Fault / 2.7% Fault
- **Mitigation:** Balanced class weights, PR-AUC as primary metric
- **Recommendation:** Collect more fault examples, consider SMOTE

### Missing Values
- **High missingness** (>95%) in many features
- **Strategy:** Indicators + pipeline imputation
- **Caution:** Validate missingness patterns with domain experts

---

## 🔄 Next Steps

### Immediate (Week 1-2)
- [ ] Data leakage investigation
- [ ] Time-based holdout validation
- [ ] Feature exclusion audit

### Short-term (Month 1-3)
- [ ] Feature importance analysis (SHAP values)
- [ ] Threshold optimization for business objectives
- [ ] Additional model comparison (Random Forest, XGBoost)

### Medium-term (Quarter 1-2)
- [ ] Production deployment (Docker, API)
- [ ] Monitoring system setup
- [ ] Model retraining pipeline
- [ ] A/B testing framework

See `reports/phase1_summary.md` Section 7 for complete roadmap.

---

## 🤝 Contributing

### Code Style
- Follow PEP 8 conventions
- Use type hints
- Include docstrings
- Add unit tests

### Git Workflow
```bash
# Create feature branch
git checkout -b feature/your-feature

# Make changes and commit
git add .
git commit -m "feat: your feature description"

# Push and create PR
git push origin feature/your-feature
```

---

## 📞 Support

### Issues & Questions
- Check `reports/phase1_summary.md` first
- Review README_INFERENCE.md for inference questions
- Open GitHub issue for bugs

### Contact
- Data Science Team: [contact info]
- DevOps Team: [contact info]

---

## 📜 License

[Specify license here]

---

## 🙏 Acknowledgments

- Data provided by [source]
- Built with scikit-learn, pandas, and Python ecosystem
- Claude Code assisted in development

---

**Version:** 1.0.0 (Phase 1)
**Last Updated:** October 21, 2025
**Status:** ✅ Ready for validation and production deployment preparation
