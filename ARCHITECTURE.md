# System Architecture - Predictive Maintenance

## Overview

This document describes the complete architecture of the predictive maintenance system, including data flow, component interactions, and deployment topology.

---

## Component Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          PREDICTIVE MAINTENANCE SYSTEM                       │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         DATA INGESTION LAYER                            │ │
│  │                                                                          │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐│ │
│  │  │   Sensor     │  │ Environmental│  │  Fault Stop  │  │   Machine   ││ │
│  │  │  Telemetry   │  │  Conditions  │  │     Logs     │  │  Metadata   ││ │
│  │  │              │  │              │  │              │  │             ││ │
│  │  │  150k rows   │  │   16k rows   │  │   7.3k rows  │  │   8 rows    ││ │
│  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬──────┘│ │
│  └─────────┼──────────────────┼──────────────────┼──────────────────┼──────┘ │
│            │                  │                  │                  │        │
│            └──────────────────┴──────────────────┴──────────────────┘        │
│                                       │                                       │
│  ┌────────────────────────────────────┼────────────────────────────────────┐ │
│  │                    FEATURE ENGINEERING LAYER                            │ │
│  │                                    │                                     │ │
│  │                                    ▼                                     │ │
│  │                        ┌───────────────────────┐                        │ │
│  │                        │   Deduplication       │                        │ │
│  │                        │   (280 dups removed)  │                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  │                                    ▼                                     │ │
│  │                        ┌───────────────────────┐                        │ │
│  │                        │  Time-Series Merge    │                        │ │
│  │                        │  (Proper joins)       │                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  │                        ┌───────────▼───────────┐                        │ │
│  │                        │  Rolling Windows      │                        │ │
│  │                        │  (30 features, 0% NaN)│                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  │                        ┌───────────▼───────────┐                        │ │
│  │                        │  Time-Window Labeling │                        │ │
│  │                        │  (24h before fault)   │                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  │                        ┌───────────▼───────────┐                        │ │
│  │                        │  Leakage Removal      │                        │ │
│  │                        │  (6 cols removed)     │                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  │                        ┌───────────▼───────────┐                        │ │
│  │                        │  Final Deduplication  │                        │ │
│  │                        │  (0 dups found)       │                        │ │
│  │                        └───────────┬───────────┘                        │ │
│  │                                    │                                     │ │
│  └────────────────────────────────────┼─────────────────────────────────────┘ │
│                                       │                                       │
│                                       ▼                                       │
│                          ┌──────────────────────┐                            │
│                          │   Processed Data     │                            │
│                          │  (Parquet, 16.2 MB)  │                            │
│                          │   140k × 47 cols     │                            │
│                          └──────────┬───────────┘                            │
│                                     │                                        │
│  ┌──────────────────────────────────┼──────────────────────────────────────┐ │
│  │                     MODEL TRAINING LAYER                                │ │
│  │                                  │                                       │ │
│  │                                  ▼                                       │ │
│  │                    ┌──────────────────────────┐                         │ │
│  │                    │  Duplicate Detection     │                         │ │
│  │                    │  (0 dups ✓)              │                         │ │
│  │                    └────────────┬─────────────┘                         │ │
│  │                                 │                                        │ │
│  │                                 ▼                                        │ │
│  │                    ┌──────────────────────────┐                         │ │
│  │                    │  Train/Test Split        │                         │ │
│  │                    │  (80/20, stratified)     │                         │ │
│  │                    └─────┬──────────┬─────────┘                         │ │
│  │                          │          │                                    │ │
│  │                  Train   │          │   Test                             │ │
│  │                 112k ────┘          └──── 28k                            │ │
│  │                          │          │                                    │ │
│  │                          ▼          │                                    │ │
│  │            ┌─────────────────────┐  │                                    │ │
│  │            │  Leakage Validation │  │                                    │ │
│  │            │  (0 overlap ✓)      │  │                                    │ │
│  │            └─────────┬───────────┘  │                                    │ │
│  │                      │              │                                    │ │
│  │                      ▼              │                                    │ │
│  │            ┌─────────────────────┐  │                                    │ │
│  │            │  Preprocessing      │  │                                    │ │
│  │            │  - Imputation       │  │                                    │ │
│  │            │  - Scaling          │  │                                    │ │
│  │            │  - Encoding         │  │                                    │ │
│  │            └─────────┬───────────┘  │                                    │ │
│  │                      │              │                                    │ │
│  │                      ▼              │                                    │ │
│  │            ┌─────────────────────┐  │                                    │ │
│  │            │  XGBoost Training   │  │                                    │ │
│  │            │  - n_est=200        │  │                                    │ │
│  │            │  - depth=6          │  │                                    │ │
│  │            │  - scale_pos=2.61   │  │                                    │ │
│  │            └─────────┬───────────┘  │                                    │ │
│  │                      │              │                                    │ │
│  │                      └──────────────┼────────────┐                       │ │
│  │                                     │            │                       │ │
│  │                                     ▼            ▼                       │ │
│  │                          ┌──────────────┐  ┌──────────────┐             │ │
│  │                          │  Evaluation  │  │   Threshold  │             │ │
│  │                          │  Metrics     │  │  Optimization│             │ │
│  │                          └──────┬───────┘  └──────┬───────┘             │ │
│  │                                 │                 │                      │ │
│  └─────────────────────────────────┼─────────────────┼──────────────────────┘ │
│                                    │                 │                       │
│                                    ▼                 ▼                       │
│                          ┌──────────────────────────────┐                   │
│                          │    Trained Model Pipeline    │                   │
│                          │    (best_model.joblib)       │                   │
│                          │         8.2 MB               │                   │
│                          └──────────────┬───────────────┘                   │
│                                         │                                    │
│  ┌──────────────────────────────────────┼────────────────────────────────┐  │
│  │                       INFERENCE LAYER                                  │  │
│  │                                      │                                  │  │
│  │                                      ▼                                  │  │
│  │                          ┌───────────────────────┐                     │  │
│  │                          │    Model Loader       │                     │  │
│  │                          │    (Singleton)        │                     │  │
│  │                          └───────────┬───────────┘                     │  │
│  │                                      │                                  │  │
│  │                                      ▼                                  │  │
│  │            ┌─────────────────────────────────────────┐                 │  │
│  │            │          FastAPI Application            │                 │  │
│  │            │                                          │                 │  │
│  │            │  ┌────────────────────────────────────┐ │                 │  │
│  │            │  │  /health (GET)                     │ │                 │  │
│  │            │  │  Returns: {"status": "healthy"}    │ │                 │  │
│  │            │  └────────────────────────────────────┘ │                 │  │
│  │            │                                          │                 │  │
│  │            │  ┌────────────────────────────────────┐ │                 │  │
│  │            │  │  /predict (POST)                   │ │                 │  │
│  │            │  │  Input: JSON with 46 features      │ │                 │  │
│  │            │  │  Output: Prediction + probability  │ │                 │  │
│  │            │  └────────────────────────────────────┘ │                 │  │
│  │            │                                          │                 │  │
│  │            │  ┌────────────────────────────────────┐ │                 │  │
│  │            │  │  /predict/batch (POST)             │ │                 │  │
│  │            │  │  Input: Array of feature dicts     │ │                 │  │
│  │            │  │  Output: Array of predictions      │ │                 │  │
│  │            │  └────────────────────────────────────┘ │                 │  │
│  │            │                                          │                 │  │
│  │            │  ┌────────────────────────────────────┐ │                 │  │
│  │            │  │  /metrics (GET)                    │ │                 │  │
│  │            │  │  Returns: Model metadata + stats   │ │                 │  │
│  │            │  └────────────────────────────────────┘ │                 │  │
│  │            └──────────────┬───────────────────────────┘                 │  │
│  │                           │                                             │  │
│  │                           ▼                                             │  │
│  │            ┌──────────────────────────────┐                            │  │
│  │            │  Input Validation            │                            │  │
│  │            │  - Type checking              │                            │  │
│  │            │  - Range validation           │                            │  │
│  │            │  - Missing value handling     │                            │  │
│  │            └──────────────┬───────────────┘                            │  │
│  │                           │                                             │  │
│  │                           ▼                                             │  │
│  │            ┌──────────────────────────────┐                            │  │
│  │            │  Prediction Pipeline         │                            │  │
│  │            │  - Preprocessing             │                            │  │
│  │            │  - Model inference           │                            │  │
│  │            │  - Threshold application     │                            │  │
│  │            └──────────────┬───────────────┘                            │  │
│  │                           │                                             │  │
│  │                           ▼                                             │  │
│  │            ┌──────────────────────────────┐                            │  │
│  │            │  Response Formatting         │                            │  │
│  │            │  - JSON serialization        │                            │  │
│  │            │  - Confidence scoring        │                            │  │
│  │            │  - Recommendations           │                            │  │
│  │            └──────────────┬───────────────┘                            │  │
│  │                           │                                             │  │
│  └───────────────────────────┼─────────────────────────────────────────────┘  │
│                              │                                                │
│  ┌───────────────────────────┼─────────────────────────────────────────────┐ │
│  │                    MONITORING LAYER                                     │ │
│  │                           │                                              │ │
│  │                           ▼                                              │ │
│  │            ┌──────────────────────────────┐                             │ │
│  │            │  Prediction Logger           │                             │ │
│  │            │  - Input logging             │                             │ │
│  │            │  - Output logging            │                             │ │
│  │            │  - Latency tracking          │                             │ │
│  │            └──────────────┬───────────────┘                             │ │
│  │                           │                                              │ │
│  │                           ▼                                              │ │
│  │            ┌──────────────────────────────┐                             │ │
│  │            │  Metrics Collector           │                             │ │
│  │            │  - Prediction distribution   │                             │ │
│  │            │  - Confidence distribution   │                             │ │
│  │            │  - Error rates               │                             │ │
│  │            └──────────────┬───────────────┘                             │ │
│  │                           │                                              │ │
│  │                           ▼                                              │ │
│  │            ┌──────────────────────────────┐                             │ │
│  │            │  Drift Detector              │                             │ │
│  │            │  - Feature distribution      │                             │ │
│  │            │  - Prediction distribution   │                             │ │
│  │            │  - Performance trends        │                             │ │
│  │            └──────────────┬───────────────┘                             │ │
│  │                           │                                              │ │
│  │                           ▼                                              │ │
│  │            ┌──────────────────────────────┐                             │ │
│  │            │  Alerting System             │                             │ │
│  │            │  - Drift alerts              │                             │ │
│  │            │  - Error alerts              │                             │ │
│  │            │  - Performance alerts        │                             │ │
│  │            └──────────────────────────────┘                             │ │
│  │                                                                          │ │
│  └──────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow Diagram

### Training Data Flow

```
Raw CSVs (9 files)
    │
    ├─ sensor_telemetry.csv (150k rows)
    ├─ environmental_conditions.csv (16k rows)
    ├─ fault_stop_logs.csv (7.3k rows)
    ├─ machine_metadata.csv (8 rows)
    └─ [5 other files]
    │
    ▼
┌───────────────────────┐
│  load_and_deduplicate │  ← Remove 280 duplicates
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  parse_timestamps     │  ← Convert to datetime
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  merge_time_series    │  ← Proper joins (not concat)
│                       │
│  1. Base: sensor      │
│  2. Add: rolling      │
│  3. Label: faults     │  ← Time-window approach (24h)
│  4. Merge: env        │  ← On timestamp
│  5. Merge: metadata   │  ← On machine_id
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  remove_leakage       │  ← Drop 6 columns
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  final_deduplication  │  ← Verify 0 dups
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  clean_feature_names  │  ← Sanitize column names
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  optimize_dtypes      │  ← Memory optimization
└───────┬───────────────┘
        │
        ▼
model_input.parquet (140k × 47)
        │
        ▼
┌───────────────────────┐
│  train_test_split     │  ← 80/20, stratified
│  + leakage validation │  ← Check 0 overlap
└────┬────────────┬─────┘
     │            │
  Train        Test
  112k         28k
     │            │
     ▼            │
┌────────────┐    │
│  XGBoost   │    │
│  Training  │    │
└─────┬──────┘    │
      │           │
      └───────────┼──────┐
                  │      │
                  ▼      ▼
            ┌──────────────────┐
            │  Model Pipeline  │
            │  (joblib)        │
            └──────────────────┘
```

### Inference Data Flow

```
Client Request (JSON)
        │
        ▼
┌───────────────────────┐
│  FastAPI Endpoint     │
│  /predict (POST)      │
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  Input Validation     │
│  - Check 46 features  │
│  - Type validation    │
│  - Range validation   │
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  Convert to DataFrame │
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  Model Prediction     │
│  pipeline.predict()   │
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  Threshold Application│
│  y_pred = proba >= t  │
└───────┬───────────────┘
        │
        ▼
┌───────────────────────┐
│  Response Formatting  │
│  - prediction         │
│  - probability        │
│  - confidence         │
│  - recommendation     │
└───────┬───────────────┘
        │
        ├────────────────┐
        │                │
        ▼                ▼
JSON Response    Monitoring Log
```

---

## Deployment Architecture

### Local Development

```
┌─────────────────────────────────────────┐
│          Development Machine            │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Python Virtual Environment       │ │
│  │                                   │ │
│  │  ├─ scripts/extract_features.py  │ │
│  │  ├─ scripts/train_model.py       │ │
│  │  └─ api/main.py                  │ │
│  └───────────────────────────────────┘ │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Data Storage                     │ │
│  │  ├─ data/raw/*.csv                │ │
│  │  └─ data/processed/*.parquet      │ │
│  └───────────────────────────────────┘ │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Model Storage                    │ │
│  │  └─ models/best_model.joblib      │ │
│  └───────────────────────────────────┘ │
│                                         │
└─────────────────────────────────────────┘
```

### Docker Deployment

```
┌─────────────────────────────────────────┐
│          Docker Container               │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Base Image: python:3.12-slim     │ │
│  └───────────────────────────────────┘ │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Application Layer                │ │
│  │  ├─ /app/api/main.py              │ │
│  │  ├─ /app/src/*.py                 │ │
│  │  └─ /app/models/best_model.joblib │ │
│  └───────────────────────────────────┘ │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │  Web Server (uvicorn)             │ │
│  │  Port: 8000                       │ │
│  └───────────────────────────────────┘ │
│                                         │
└─────────────────┬───────────────────────┘
                  │
                  │ Port 8000
                  │
                  ▼
          [Host Machine]
```

### Production Deployment

```
                    ┌──────────────┐
                    │  Load        │
                    │  Balancer    │
                    └──────┬───────┘
                           │
            ┌──────────────┼──────────────┐
            │              │              │
            ▼              ▼              ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │  API Server  │ │  API Server  │ │  API Server  │
    │  Instance 1  │ │  Instance 2  │ │  Instance 3  │
    │              │ │              │ │              │
    │  Port: 8000  │ │  Port: 8000  │ │  Port: 8000  │
    └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
           │                │                │
           └────────────────┼────────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │  Monitoring  │
                    │  Service     │
                    └──────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │  Alerting    │
                    │  Service     │
                    └──────────────┘
```

---

## Technology Stack

### Core Components

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| Language | Python | 3.12+ | Core development |
| ML Framework | XGBoost | 2.0+ | Model training |
| ML Library | scikit-learn | 1.3+ | Preprocessing, metrics |
| Data Processing | pandas | 2.1+ | Data manipulation |
| Numerical | numpy | 1.24+ | Array operations |
| API Framework | FastAPI | 0.104+ | REST API |
| Web Server | uvicorn | 0.24+ | ASGI server |
| Serialization | joblib | 1.3+ | Model persistence |
| Validation | pydantic | 2.5+ | Input validation |

### Optional Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Containerization | Docker | 24+ | Deployment |
| Visualization | matplotlib | 3.8+ | Plotting |
| Monitoring | Python logging | Built-in | Logging |
| Testing | pytest | 7.4+ | Unit tests |

---

## Security Architecture

### Authentication Flow

```
Client Request
    │
    ▼
┌───────────────┐
│  API Gateway  │  ← API Key validation
└───────┬───────┘
        │
        ▼ (if valid)
┌───────────────┐
│  Rate Limiter │  ← 100 req/min per IP
└───────┬───────┘
        │
        ▼ (if not rate limited)
┌───────────────┐
│  API Handler  │
└───────────────┘
```

### Data Security

```
┌─────────────────────────────────┐
│  Encrypted at Rest              │
│  - Model files (.joblib)        │
│  - Training data (parquet)      │
│  - Logs (predictions)           │
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Encrypted in Transit           │
│  - HTTPS/TLS for API            │
│  - Internal service mesh        │
└─────────────────────────────────┘
```

---

## Scaling Strategy

### Horizontal Scaling

```
Single Instance (200 req/s)
    │
    ▼ Load increases
Multiple Instances (600 req/s)
    │
    │  ┌─────────┐
    ├─▶│ Server 1│
    │  └─────────┘
    │  ┌─────────┐
    ├─▶│ Server 2│
    │  └─────────┘
    │  ┌─────────┐
    └─▶│ Server 3│
       └─────────┘
```

### Vertical Scaling

```
Current: n_estimators=200 (15s training)
    │
    ▼ More complex patterns
Scaled: n_estimators=500 (40s training)
    │
    ▼ Very complex patterns
Scaled: n_estimators=1000 (80s training)
```

---

## Monitoring Architecture

```
┌──────────────────────────────────┐
│      API Server (Prediction)     │
└────────────┬─────────────────────┘
             │
             ├────────────────┐
             │                │
             ▼                ▼
    ┌─────────────┐   ┌─────────────┐
    │  Prediction │   │  Performance│
    │  Logger     │   │  Tracker    │
    └──────┬──────┘   └──────┬──────┘
           │                 │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │  Metrics Storage│
           └────────┬─────────┘
                    │
                    ▼
           ┌─────────────────┐
           │  Drift Detector │
           └────────┬─────────┘
                    │
                    ▼
           ┌─────────────────┐
           │  Alert Manager  │
           └─────────────────┘
```

---

## Backup and Recovery

### Model Versioning

```
models/
├── best_model.joblib         ← Current production model
├── model_v2.0_20251126.joblib ← Versioned backup
├── model_v1.5_20251026.joblib ← Previous version
└── model_metadata.json        ← Version tracking
```

### Data Backup

```
data/
├── raw/
│   └── backup_20251126/      ← Daily raw data backups
├── processed/
│   └── backup_20251126/      ← Daily processed data backups
└── predictions/
    └── archive_202511/       ← Monthly prediction archives
```

---

## Performance Optimization

### Caching Strategy

```
┌──────────────────────┐
│  Model Singleton     │  ← Load once at startup
└──────────────────────┘
         │
         ▼
┌──────────────────────┐
│  Feature Cache       │  ← Cache computed features
└──────────────────────┘
         │
         ▼
┌──────────────────────┐
│  Response Cache      │  ← Cache predictions (optional)
└──────────────────────┘
```

### Memory Management

```
Feature Extraction:
  - Type optimization (float64 → float32)
  - Early column filtering
  - Explicit garbage collection
  - Result: 52% memory reduction

Model Training:
  - Batch processing
  - Pipeline approach (no intermediate copies)
  - Memory-efficient imputation
  - Result: 156 MB peak memory

Inference:
  - Model loaded once (singleton pattern)
  - Batch predictions for efficiency
  - Result: <50ms per prediction
```

---

## API Endpoints

### Health Check

```
GET /health

Response:
{
  "status": "healthy",
  "model_loaded": true,
  "version": "2.0"
}
```

### Single Prediction

```
POST /predict

Request:
{
  "features": {
    "temperature_C": 75.2,
    "vibration_mm_s": 2.8,
    ...  # 46 features total
  }
}

Response:
{
  "prediction": 1,
  "fault_probability": 0.7234,
  "confidence": "high",
  "recommendation": "Schedule maintenance within 24 hours"
}
```

### Batch Prediction

```
POST /predict/batch

Request:
{
  "features": [
    { "temperature_C": 75.2, ... },
    { "temperature_C": 68.4, ... },
    ...
  ]
}

Response:
{
  "predictions": [
    {"prediction": 1, "probability": 0.72},
    {"prediction": 0, "probability": 0.23},
    ...
  ]
}
```

### Model Metrics

```
GET /metrics

Response:
{
  "model_type": "XGBClassifier",
  "training_date": "2025-11-26",
  "test_roc_auc": 0.6996,
  "test_pr_auc": 0.4528,
  "optimal_threshold": 0.4502
}
```

---

## Error Handling

```
Request
  │
  ▼
┌─────────────────┐
│ Input Validation│
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
 Valid?      No ─→ 400 Bad Request
    │
   Yes
    │
    ▼
┌─────────────────┐
│ Model Inference │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
Success?     No ─→ 500 Internal Error
    │
   Yes
    │
    ▼
┌─────────────────┐
│ Return Response │
└─────────────────┘
```

---

**Document Version:** 2.0
**Last Updated:** 2025-11-26
