# Predictive Maintenance Project

A machine learning project for forecasting equipment failures and optimizing maintenance schedules.

## Project Structure

```
predictive-maintenance-project/
├── data/
│   ├── raw/           # Original, immutable data
│   └── processed/     # Cleaned and transformed data
├── notebooks/         # Jupyter notebooks for exploration and analysis
├── src/              # Source code for the project
├── models/           # Trained models and model artifacts
├── reports/          # Generated analysis reports and figures
├── requirements.txt  # Python dependencies
└── README.md        # Project documentation
```

## Setup

### 1. Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Register Jupyter kernel

```bash
python -m ipykernel install --user --name=pm-env --display-name="Python (pm-env)"
```

## Usage

Start Jupyter notebook:

```bash
jupyter notebook
```

Select the "Python (pm-env)" kernel when creating or opening notebooks.

## Project Components

- **Data Layer**: Sensor data ingestion and preprocessing
- **Feature Engineering**: Time-series features and statistical aggregations
- **Modeling**: Training pipelines and model evaluation
- **Inference**: Prediction services and alert generation
- **Monitoring**: Performance tracking and drift detection

## Requirements

- Python 3.8+
- See requirements.txt for package dependencies
