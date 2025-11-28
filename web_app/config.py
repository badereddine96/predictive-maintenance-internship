"""
Configuration settings for the web application.
"""

import os
from pathlib import Path

# Project root (parent of web_app/)
PROJECT_ROOT = Path(__file__).parent.parent

# Model path (relative to project root)
MODEL_PATH = PROJECT_ROOT / 'models' / 'best_model.joblib'

# Database configuration
SQLALCHEMY_DATABASE_URI = f'sqlite:///{PROJECT_ROOT / "web_app" / "database" / "predictions.db"}'
SQLALCHEMY_TRACK_MODIFICATIONS = False

# Flask configuration
SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() == 'true'

# Application settings
APP_NAME = 'Predictive Maintenance'
APP_VERSION = '2.0'

# Prediction thresholds
DEFAULT_THRESHOLD = 0.45  # Optimal threshold from training
THRESHOLD_MIN = 0.0
THRESHOLD_MAX = 1.0

# Pagination
PREDICTIONS_PER_PAGE = 20
