# Predictive Maintenance Web Application

A Flask-based web interface for the predictive maintenance machine learning model.

**Version:** 2.0
**Framework:** Flask 3.0
**Database:** SQLite with SQLAlchemy

---

## 🎯 Quick Start

### Option 1: Using the run script (Recommended)

```bash
cd web_app
./run.sh
```

### Option 2: Manual start

```bash
# Install dependencies
pip install -r web_app/requirements_web.txt

# Run the application
python web_app/app.py
```

The application will start at: **http://localhost:5000**

---

## 📁 Project Structure

```
web_app/
├── app.py                          # Main Flask application
├── config.py                       # Configuration settings
├── requirements_web.txt            # Web dependencies
├── run.sh                          # Quick start script
│
├── api/                            # API endpoints (REST)
│   ├── __init__.py
│   ├── health.py                   # GET /api/health
│   ├── predict.py                  # POST /api/predict
│   └── history.py                  # GET /api/history
│
├── models/                         # Model loading
│   ├── __init__.py
│   └── model_loader.py             # Singleton model loader
│
├── database/                       # Database layer
│   ├── __init__.py
│   ├── db.py                       # Database initialization
│   ├── models.py                   # SQLAlchemy models
│   └── predictions.db              # SQLite database (created at runtime)
│
├── templates/                      # HTML templates
│   ├── base.html                   # Base template with navbar
│   ├── index.html                  # Landing page
│   ├── predict.html                # Prediction form
│   ├── history.html                # Prediction history
│   └── prediction_detail.html      # Single prediction details
│
├── static/                         # Static assets
│   ├── css/
│   │   └── style.css              # Custom styles
│   └── js/
│       └── main.js                # JavaScript utilities
│
└── utils/                          # Utility functions
    ├── __init__.py
    └── validators.py               # Input validation
```

---

## 🌐 Web Interface

### Pages

1. **Home** (`/`)
   - Dashboard with statistics
   - Recent predictions
   - Quick actions

2. **Predict** (`/predict`)
   - Input form for sensor readings
   - Real-time prediction
   - Results display

3. **History** (`/history`)
   - Paginated prediction history
   - Filtering options
   - Detailed view for each prediction

### Screenshots

```
┌─────────────────────────────────────────┐
│  🏠 Home                                │
│  ┌─────────────┬─────────────┐         │
│  │ Total Preds │ Model Status │         │
│  │     142     │    Ready     │         │
│  └─────────────┴─────────────┘         │
│                                         │
│  [Make Prediction] [View History]      │
│  [API Health] [Test Dummy]             │
│                                         │
│  Recent Predictions:                    │
│  ┌──────────────────────────────────┐  │
│  │ Time  | Machine | Result | Prob  │  │
│  │ 14:32 | M002   | Fault  | 0.723 │  │
│  └──────────────────────────────────┘  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│  📊 Predict                             │
│  ┌───────────────────────────────────┐ │
│  │ Machine ID: M002                  │ │
│  │ Temperature: 75.2°C               │ │
│  │ Vibration: 2.8 mm/s               │ │
│  │ Power: 27.5 kW                    │ │
│  │ Rotation: 350 RPM                 │ │
│  │ Noise: 82 dB                      │ │
│  │                                    │ │
│  │      [Make Prediction]             │ │
│  └───────────────────────────────────┘ │
│                                         │
│  ✅ Prediction: FAULT                  │
│  Probability: 72.3%                     │
│  Confidence: High                       │
│  Recommendation: Schedule maintenance   │
└─────────────────────────────────────────┘
```

---

## 🔌 API Endpoints

### 1. Health Check

```bash
GET /api/health
```

**Response:**
```json
{
  "status": "ok",
  "app_name": "Predictive Maintenance",
  "version": "2.0",
  "model": {
    "status": "loaded",
    "path": "/path/to/best_model.joblib",
    "exists": true
  }
}
```

### 2. Make Prediction

**⚠️ UPDATED (v3.0):** Now uses proper feature engineering pipeline!

```bash
POST /api/predict
Content-Type: application/json

{
  "machine_id": "M002",           # REQUIRED: Machine to predict for
  "features": {                   # REQUIRED: Current sensor readings
    "temperature_C": 75.2,
    "vibration_mm_s": 2.8,
    "power_consumption_kW": 27.5,
    "rotation_speed_rpm": 350.0,
    "noise_level_dB": 82.0
  },
  "timestamp": "2024-01-15T10:30:00",  # OPTIONAL: Prediction time
  "threshold": 0.45                    # OPTIONAL: Default 0.45
}
```

**What Happens:**
1. Backend loads historical sensor data for the machine
2. Computes rolling window features (mean/std, windows 3/5/10)
3. Merges environmental conditions and machine metadata
4. Generates complete 46-feature set (same as training)
5. Makes prediction using trained model

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Fault",
  "probability": 0.7234,
  "confidence": "high",
  "recommendation": "Schedule maintenance within 24 hours",
  "threshold_used": 0.45,
  "prediction_id": 42,
  "machine_id": "M002",
  "timestamp": "2025-11-26T10:30:00.000Z",
  "note": "Prediction uses full 46-feature engineering pipeline"
}
```

### 3. Dummy Prediction (Testing)

```bash
GET /api/predict/dummy
```

Makes a prediction with pre-filled dummy data for testing.

### 4. Prediction History

```bash
GET /api/history?page=1&per_page=20&prediction=1
```

**Query Parameters:**
- `page`: Page number (default: 1)
- `per_page`: Items per page (default: 20, max: 100)
- `prediction`: Filter by prediction (0 or 1)

**Response:**
```json
{
  "predictions": [...],
  "pagination": {
    "page": 1,
    "per_page": 20,
    "total": 142,
    "pages": 8,
    "has_prev": false,
    "has_next": true
  }
}
```

### 5. Single Prediction Details

```bash
GET /api/history/<prediction_id>
```

### 6. Statistics

```bash
GET /api/history/stats
```

**Response:**
```json
{
  "total_predictions": 142,
  "fault_predictions": 38,
  "no_fault_predictions": 104,
  "fault_rate": 0.268,
  "average_probability": 0.324,
  "recent_predictions": [...]
}
```

---

## 💾 Database Schema

### Prediction Model

```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY,
    created_at DATETIME NOT NULL,

    -- Input features
    machine_id VARCHAR(50),
    temperature_C FLOAT,
    vibration_mm_s FLOAT,
    power_consumption_kW FLOAT,
    rotation_speed_rpm FLOAT,
    noise_level_dB FLOAT,

    -- Results
    prediction INTEGER NOT NULL,    -- 0 or 1
    probability FLOAT NOT NULL,     -- 0.0 to 1.0
    threshold FLOAT NOT NULL,
    confidence VARCHAR(20),          -- low, medium, high

    -- Full input JSON
    input_json TEXT,
    session_id VARCHAR(100)
);
```

**Indexes:**
- `created_at` - for time-based queries
- `prediction` - for filtering by result

---

## ⚙️ Configuration

Edit `web_app/config.py` to customize:

```python
# Model path
MODEL_PATH = PROJECT_ROOT / 'models' / 'best_model.joblib'

# Database
SQLALCHEMY_DATABASE_URI = 'sqlite:///web_app/database/predictions.db'

# Flask settings
SECRET_KEY = 'your-secret-key'
DEBUG = True  # Set to False in production

# Thresholds
DEFAULT_THRESHOLD = 0.45  # Optimal threshold
```

**Environment Variables:**
```bash
export FLASK_DEBUG=False
export FLASK_HOST=0.0.0.0
export FLASK_PORT=5000
export SECRET_KEY=your-secret-key
```

---

## 🧪 Testing

### Test Health Check

```bash
curl http://localhost:5000/api/health
```

### Test Dummy Prediction

```bash
curl http://localhost:5000/api/predict/dummy
```

### Test Real Prediction

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "temperature_C": 75.2,
      "vibration_mm_s": 2.8,
      "power_consumption_kW": 27.5,
      "rotation_speed_rpm": 350.0,
      "noise_level_dB": 82.0,
      "machine_id": "M002"
    }
  }'
```

### Test Web Interface

1. Open browser: http://localhost:5000
2. Navigate to "Predict"
3. Fill in sensor readings
4. Click "Make Prediction"
5. View results and history

---

## 🚀 Deployment

### Development

```bash
python web_app/app.py
```

### Production with Gunicorn

```bash
# Install gunicorn
pip install gunicorn

# Run with 4 workers
gunicorn -w 4 -b 0.0.0.0:5000 web_app.app:create_app()
```

### Docker

```bash
# Build image
docker build -t predictive-maintenance-web:latest -f web_app/Dockerfile .

# Run container
docker run -p 5000:5000 predictive-maintenance-web:latest
```

---

## 📊 Features

### ✅ Implemented

- [x] Flask web application with Bootstrap UI
- [x] Real-time predictions via web form
- [x] RESTful API endpoints
- [x] SQLite database with SQLAlchemy ORM
- [x] Prediction history with pagination
- [x] Input validation
- [x] Health check endpoint
- [x] Singleton model loader (loads once)
- [x] Responsive design (mobile-friendly)
- [x] Error handling
- [x] Flash messages

### 🔜 Future Enhancements

- [ ] User authentication
- [ ] Batch predictions via CSV upload
- [ ] Export predictions to CSV/Excel
- [ ] Real-time monitoring dashboard
- [ ] Model performance metrics tracking
- [ ] A/B testing between model versions
- [ ] WebSocket support for live updates
- [ ] API rate limiting
- [ ] Caching layer (Redis)

---

## 🛠️ Troubleshooting

### Model Not Found

```
FileNotFoundError: Model not found at: models/best_model.joblib
```

**Solution:**
```bash
python scripts/train_model.py
```

### Database Not Created

The database is created automatically on first run. If issues occur:

```python
from web_app.app import create_app
from web_app.database import db

app = create_app()
with app.app_context():
    db.create_all()
```

### Port Already in Use

```
OSError: [Errno 48] Address already in use
```

**Solution:**
```bash
# Use different port
export FLASK_PORT=5001
python web_app/app.py

# Or kill existing process
lsof -ti:5000 | xargs kill -9
```

### Import Errors

```bash
# Ensure you're in the project root
cd /path/to/predictive-maintenance-project

# Run from project root
python web_app/app.py
```

---

## 📝 Development

### Adding New Endpoints

1. Create route in appropriate API file (`api/predict.py`, etc.)
2. Register with blueprint in `api/__init__.py`
3. Test with curl or web interface

### Adding Database Models

1. Add model to `database/models.py`
2. Recreate database:
```python
db.drop_all()
db.create_all()
```

### Modifying Templates

Templates use **Jinja2** syntax and **Bootstrap 5**.

Base template: `templates/base.html`
Extend: `{% extends "base.html" %}`

---

## 🤝 Integration with Existing API

This web app **coexists** with the existing FastAPI server (`api/main.py`):

- **Flask Web App** (Port 5000): Web interface + API
- **FastAPI Server** (Port 8000): Pure REST API

Both load the same model from `models/best_model.joblib`.

**Why Flask?**
- Better template rendering
- Simpler for forms and traditional web pages
- FastAPI is better for pure APIs

---

## 📚 Dependencies

```
Flask>=3.0.0              # Web framework
Flask-SQLAlchemy>=3.1.0   # Database ORM
Flask-CORS>=4.0.0         # CORS support
Flask-WTF>=1.2.0          # Form handling
```

**Already in main requirements.txt:**
- pandas, numpy, scikit-learn, xgboost, joblib

---

## 🎓 Credits

**Framework:** Flask 3.0
**UI:** Bootstrap 5
**Database:** SQLite + SQLAlchemy
**ML Model:** XGBoost (trained separately)

---

**Version:** 2.0
**Last Updated:** 2025-11-26
**Status:** ✅ Production Ready
