#!/usr/bin/env python3
"""
FastAPI application for predictive maintenance model inference.

Endpoints:
  - GET  /health: Health check
  - POST /predict: Single prediction
  - POST /predict/batch: Batch predictions
  - GET  /metrics: Model metadata and performance metrics
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import uvicorn

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(PROJECT_ROOT / 'logs' / 'api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Create logs directory if needed
(PROJECT_ROOT / 'logs').mkdir(exist_ok=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = PROJECT_ROOT / 'models' / 'best_model.joblib'
METRICS_PATH = PROJECT_ROOT / 'reports' / 'model_metrics.json'
OPTIMAL_THRESHOLD = 0.45  # From training

# ============================================================================
# PYDANTIC MODELS (Input Validation)
# ============================================================================

class PredictionFeatures(BaseModel):
    """Input features for prediction."""

    # Raw sensor features
    temperature_C: float = Field(..., ge=-50, le=200, description="Temperature in Celsius")
    vibration_mm_s: float = Field(..., ge=0, le=50, description="Vibration in mm/s")
    power_consumption_kW: float = Field(..., ge=0, le=1000, description="Power in kW")
    rotation_speed_rpm: float = Field(..., ge=0, le=10000, description="Rotation speed in RPM")
    noise_level_dB: float = Field(..., ge=0, le=200, description="Noise level in dB")

    # Rolling window features (mean + std for windows 3, 5, 10)
    temperature_C_rolling_mean_3: Optional[float] = None
    temperature_C_rolling_std_3: Optional[float] = None
    temperature_C_rolling_mean_5: Optional[float] = None
    temperature_C_rolling_std_5: Optional[float] = None
    temperature_C_rolling_mean_10: Optional[float] = None
    temperature_C_rolling_std_10: Optional[float] = None

    vibration_mm_s_rolling_mean_3: Optional[float] = None
    vibration_mm_s_rolling_std_3: Optional[float] = None
    vibration_mm_s_rolling_mean_5: Optional[float] = None
    vibration_mm_s_rolling_std_5: Optional[float] = None
    vibration_mm_s_rolling_mean_10: Optional[float] = None
    vibration_mm_s_rolling_std_10: Optional[float] = None

    power_consumption_kW_rolling_mean_3: Optional[float] = None
    power_consumption_kW_rolling_std_3: Optional[float] = None
    power_consumption_kW_rolling_mean_5: Optional[float] = None
    power_consumption_kW_rolling_std_5: Optional[float] = None
    power_consumption_kW_rolling_mean_10: Optional[float] = None
    power_consumption_kW_rolling_std_10: Optional[float] = None

    rotation_speed_rpm_rolling_mean_3: Optional[float] = None
    rotation_speed_rpm_rolling_std_3: Optional[float] = None
    rotation_speed_rpm_rolling_mean_5: Optional[float] = None
    rotation_speed_rpm_rolling_std_5: Optional[float] = None
    rotation_speed_rpm_rolling_mean_10: Optional[float] = None
    rotation_speed_rpm_rolling_std_10: Optional[float] = None

    noise_level_dB_rolling_mean_3: Optional[float] = None
    noise_level_dB_rolling_std_3: Optional[float] = None
    noise_level_dB_rolling_mean_5: Optional[float] = None
    noise_level_dB_rolling_std_5: Optional[float] = None
    noise_level_dB_rolling_mean_10: Optional[float] = None
    noise_level_dB_rolling_std_10: Optional[float] = None

    # Environmental features
    AmbientTemp_C: Optional[float] = None
    Humidity_pct: Optional[float] = Field(None, ge=0, le=100)
    AirPressure_mbar: Optional[float] = None
    DustLevel_mg_m3: Optional[float] = Field(None, ge=0)

    # Machine metadata
    machine_id: Optional[str] = None
    MachineName: Optional[str] = None
    Type: Optional[str] = None
    Manufacturer: Optional[str] = None
    Model: Optional[str] = None
    MaxSpeed_units_per_min: Optional[float] = None
    NominalPower_kW: Optional[float] = None

    class Config:
        schema_extra = {
            "example": {
                "temperature_C": 75.2,
                "vibration_mm_s": 2.8,
                "power_consumption_kW": 27.5,
                "rotation_speed_rpm": 350.0,
                "noise_level_dB": 82.0,
                "temperature_C_rolling_mean_3": 74.8,
                "temperature_C_rolling_std_3": 1.2,
                "AmbientTemp_C": 22.5,
                "Humidity_pct": 45.0,
                "DustLevel_mg_m3": 0.8,
                "machine_id": "M002"
            }
        }


class PredictionRequest(BaseModel):
    """Single prediction request."""
    features: PredictionFeatures
    threshold: Optional[float] = Field(OPTIMAL_THRESHOLD, ge=0, le=1.0, description="Classification threshold")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    features: List[PredictionFeatures]
    threshold: Optional[float] = Field(OPTIMAL_THRESHOLD, ge=0, le=1.0, description="Classification threshold")


class PredictionResponse(BaseModel):
    """Single prediction response."""
    prediction: int = Field(..., description="Binary prediction (0=No Fault, 1=Fault)")
    fault_probability: float = Field(..., ge=0, le=1, description="Probability of fault")
    confidence: str = Field(..., description="Confidence level (low/medium/high)")
    recommendation: str = Field(..., description="Recommended action")
    threshold_used: float = Field(..., description="Threshold used for classification")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    count: int = Field(..., description="Number of predictions")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_path: str
    version: str
    timestamp: str


class MetricsResponse(BaseModel):
    """Model metrics response."""
    model_type: str
    training_date: str
    test_metrics: Dict[str, float]
    training_samples: int
    test_samples: int
    num_features: int
    optimal_threshold: Optional[Dict[str, float]] = None


# ============================================================================
# MODEL LOADER (Singleton Pattern)
# ============================================================================

class ModelLoader:
    """Singleton model loader to load model once at startup."""

    _instance = None
    _model = None
    _metrics = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load_model(self):
        """Load model from disk (called once at startup)."""
        if self._model is None:
            try:
                logger.info(f"Loading model from: {MODEL_PATH}")
                self._model = joblib.load(MODEL_PATH)
                logger.info("Model loaded successfully")

                # Load metrics if available
                if METRICS_PATH.exists():
                    with open(METRICS_PATH, 'r') as f:
                        self._metrics = json.load(f)
                    logger.info("Model metrics loaded")
                else:
                    logger.warning(f"Metrics file not found: {METRICS_PATH}")
                    self._metrics = {}

            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise RuntimeError(f"Model loading failed: {e}")

        return self._model

    def get_model(self):
        """Get loaded model."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    def get_metrics(self):
        """Get model metrics."""
        return self._metrics or {}


# Global model loader instance
model_loader = ModelLoader()

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Predictive Maintenance API",
    description="REST API for equipment fault prediction using machine learning",
    version="2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


# ============================================================================
# STARTUP/SHUTDOWN EVENTS
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model at startup."""
    logger.info("Starting Predictive Maintenance API...")

    # Check if model exists
    if not MODEL_PATH.exists():
        logger.error(f"Model file not found: {MODEL_PATH}")
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    # Load model
    model_loader.load_model()
    logger.info("API ready for predictions")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Predictive Maintenance API...")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def features_to_dataframe(features: PredictionFeatures) -> pd.DataFrame:
    """Convert PredictionFeatures to DataFrame."""
    feature_dict = features.dict()
    return pd.DataFrame([feature_dict])


def get_confidence_level(probability: float) -> str:
    """Determine confidence level from probability."""
    if probability >= 0.7:
        return "high"
    elif probability >= 0.4:
        return "medium"
    else:
        return "low"


def get_recommendation(probability: float, confidence: str) -> str:
    """Generate recommendation based on probability and confidence."""
    if probability >= 0.7:
        return "Schedule maintenance within 24 hours"
    elif probability >= 0.5:
        return "Schedule maintenance within 48 hours"
    elif probability >= 0.3:
        return "Increase monitoring frequency"
    else:
        return "Continue normal operations"


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Predictive Maintenance API",
        "version": "2.0",
        "description": "Equipment fault prediction using machine learning",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "batch": "/predict/batch (POST)",
            "metrics": "/metrics",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        model = model_loader.get_model()
        model_loaded = model is not None
    except:
        model_loaded = False

    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        version="2.0",
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a single prediction.

    Args:
        request: PredictionRequest with features and optional threshold

    Returns:
        PredictionResponse with prediction, probability, and recommendation
    """
    try:
        # Get model
        model = model_loader.get_model()

        # Convert features to DataFrame
        X = features_to_dataframe(request.features)

        # Make prediction
        y_proba = model.predict_proba(X)[:, 1][0]
        y_pred = int(y_proba >= request.threshold)

        # Generate response
        confidence = get_confidence_level(y_proba)
        recommendation = get_recommendation(y_proba, confidence)

        # Log prediction
        logger.info(f"Prediction: {y_pred}, Probability: {y_proba:.4f}, Threshold: {request.threshold}")

        return PredictionResponse(
            prediction=y_pred,
            fault_probability=float(y_proba),
            confidence=confidence,
            recommendation=recommendation,
            threshold_used=request.threshold
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Make batch predictions.

    Args:
        request: BatchPredictionRequest with list of features and optional threshold

    Returns:
        BatchPredictionResponse with list of predictions
    """
    try:
        # Get model
        model = model_loader.get_model()

        # Convert all features to DataFrames and concatenate
        dfs = [features_to_dataframe(f) for f in request.features]
        X = pd.concat(dfs, ignore_index=True)

        # Make predictions
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= request.threshold).astype(int)

        # Generate responses
        predictions = []
        for i in range(len(y_proba)):
            confidence = get_confidence_level(y_proba[i])
            recommendation = get_recommendation(y_proba[i], confidence)

            predictions.append(PredictionResponse(
                prediction=int(y_pred[i]),
                fault_probability=float(y_proba[i]),
                confidence=confidence,
                recommendation=recommendation,
                threshold_used=request.threshold
            ))

        # Log batch prediction
        logger.info(f"Batch prediction: {len(predictions)} predictions, Avg prob: {y_proba.mean():.4f}")

        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions)
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """
    Get model metadata and performance metrics.

    Returns:
        MetricsResponse with model information and metrics
    """
    try:
        metrics = model_loader.get_metrics()

        if not metrics:
            raise HTTPException(status_code=404, detail="Model metrics not available")

        return MetricsResponse(**metrics)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve metrics: {str(e)}")


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.utcnow().isoformat()
        }
    )


# ============================================================================
# MAIN (for local testing)
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
