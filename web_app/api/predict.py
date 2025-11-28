"""
Prediction API endpoints with proper feature engineering.

This module implements production-ready predictions that use the same
feature engineering pipeline as training, ensuring consistent results.
"""

import json
from flask import jsonify, request
from datetime import datetime

import pandas as pd
import numpy as np

from . import api_bp
from web_app.models import get_model
from web_app.database import db, Prediction
from web_app.config import DEFAULT_THRESHOLD
from web_app.feature_engineering import build_features_for_prediction


def get_confidence_level(probability: float) -> str:
    """Determine confidence level from probability."""
    if probability >= 0.7:
        return "high"
    elif probability >= 0.4:
        return "medium"
    else:
        return "low"


def get_recommendation(probability: float) -> str:
    """Generate recommendation based on probability."""
    if probability >= 0.7:
        return "Schedule maintenance within 24 hours"
    elif probability >= 0.5:
        return "Schedule maintenance within 48 hours"
    elif probability >= 0.3:
        return "Increase monitoring frequency"
    else:
        return "Continue normal operations"


@api_bp.route('/predict', methods=['POST'])
def predict():
    """
    Make a prediction based on input features.

    This endpoint properly implements feature engineering at inference time,
    ensuring predictions use the same 46-feature schema as training.

    Expected JSON:
    {
        "machine_id": "M002",           # REQUIRED
        "timestamp": "2024-01-15T10:30:00",  # OPTIONAL (default: now)
        "features": {                   # REQUIRED
            "temperature_C": 75.2,
            "vibration_mm_s": 2.8,
            "power_consumption_kW": 27.5,
            "rotation_speed_rpm": 350.0,
            "noise_level_dB": 82.0
        },
        "threshold": 0.45               # OPTIONAL
    }

    The endpoint will:
    1. Load historical sensor data for the machine
    2. Compute rolling window features (3/5/10 windows)
    3. Merge environmental and machine metadata
    4. Generate the complete 46-feature set
    5. Make prediction using the trained model

    Returns:
        JSON with prediction results
    """
    try:
        # Get request data
        data = request.get_json()

        if not data:
            return jsonify({
                'error': 'Request body is required'
            }), 400

        # Validate required fields
        if 'machine_id' not in data:
            return jsonify({
                'error': 'Missing required field: "machine_id"'
            }), 400

        if 'features' not in data:
            return jsonify({
                'error': 'Missing required field: "features"'
            }), 400

        machine_id = data['machine_id']
        current_readings = data['features']
        threshold = data.get('threshold', DEFAULT_THRESHOLD)

        # Parse timestamp if provided
        timestamp = None
        if 'timestamp' in data and data['timestamp']:
            try:
                timestamp = datetime.fromisoformat(data['timestamp'].replace('Z', '+00:00'))
            except Exception as e:
                return jsonify({
                    'error': f'Invalid timestamp format: {e}'
                }), 400

        # Validate required sensor readings
        required_sensors = [
            'temperature_C',
            'vibration_mm_s',
            'power_consumption_kW',
            'rotation_speed_rpm',
            'noise_level_dB'
        ]

        missing_sensors = [s for s in required_sensors if s not in current_readings]
        if missing_sensors:
            return jsonify({
                'error': f'Missing required sensor readings: {missing_sensors}'
            }), 400

        # Validate threshold
        if not (0.0 <= threshold <= 1.0):
            return jsonify({
                'error': f'Threshold must be between 0.0 and 1.0, got {threshold}'
            }), 400

        # Build complete feature set using feature engineering pipeline
        try:
            X = build_features_for_prediction(
                machine_id=machine_id,
                timestamp=timestamp,
                current_readings=current_readings
            )
        except FileNotFoundError as e:
            return jsonify({
                'error': f'Raw data not found: {e}. Please ensure sensor_telemetry.csv exists in data/raw/'
            }), 500
        except ValueError as e:
            return jsonify({
                'error': f'Feature engineering failed: {e}'
            }), 400
        except Exception as e:
            return jsonify({
                'error': f'Failed to build features: {e}',
                'type': type(e).__name__
            }), 500

        # Load model
        model = get_model()

        # Make prediction
        try:
            y_proba = model.predict_proba(X)[:, 1][0]
            y_pred = int(y_proba >= threshold)
        except Exception as e:
            return jsonify({
                'error': f'Model prediction failed: {e}',
                'type': type(e).__name__
            }), 500

        # Generate metadata
        confidence = get_confidence_level(y_proba)
        recommendation = get_recommendation(y_proba)

        # Save to database
        prediction_record = Prediction(
            machine_id=machine_id,
            temperature_C=current_readings.get('temperature_C'),
            vibration_mm_s=current_readings.get('vibration_mm_s'),
            power_consumption_kW=current_readings.get('power_consumption_kW'),
            rotation_speed_rpm=current_readings.get('rotation_speed_rpm'),
            noise_level_dB=current_readings.get('noise_level_dB'),
            prediction=y_pred,
            probability=float(y_proba),
            threshold=threshold,
            confidence=confidence,
            input_json=json.dumps({
                'machine_id': machine_id,
                'timestamp': timestamp.isoformat() if timestamp else None,
                'features': current_readings
            }),
            session_id=request.headers.get('X-Session-ID')
        )

        db.session.add(prediction_record)
        db.session.commit()

        # Return results
        response = {
            'prediction': y_pred,
            'prediction_label': 'Fault' if y_pred == 1 else 'No Fault',
            'probability': float(y_proba),
            'confidence': confidence,
            'recommendation': recommendation,
            'threshold_used': threshold,
            'prediction_id': prediction_record.id,
            'machine_id': machine_id,
            'timestamp': (timestamp or datetime.utcnow()).isoformat(),
            'note': 'Prediction uses full 46-feature engineering pipeline'
        }

        return jsonify(response), 200

    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'type': type(e).__name__,
            'traceback': traceback.format_exc()
        }), 500


@api_bp.route('/predict/dummy', methods=['GET'])
def predict_dummy():
    """
    Make a prediction with dummy data (for testing).

    Uses the proper feature engineering pipeline with dummy sensor readings.

    Returns:
        JSON with prediction results
    """
    # Dummy current sensor readings
    dummy_readings = {
        'temperature_C': 75.2,
        'vibration_mm_s': 2.8,
        'power_consumption_kW': 27.5,
        'rotation_speed_rpm': 350.0,
        'noise_level_dB': 82.0,
    }

    dummy_machine_id = 'M002'

    try:
        # Build complete feature set
        X = build_features_for_prediction(
            machine_id=dummy_machine_id,
            current_readings=dummy_readings
        )

        # Load model
        model = get_model()

        # Make prediction
        threshold = DEFAULT_THRESHOLD
        y_proba = model.predict_proba(X)[:, 1][0]
        y_pred = int(y_proba >= threshold)

        # Generate metadata
        confidence = get_confidence_level(y_proba)
        recommendation = get_recommendation(y_proba)

        # Return results
        response = {
            'prediction': y_pred,
            'prediction_label': 'Fault' if y_pred == 1 else 'No Fault',
            'probability': float(y_proba),
            'confidence': confidence,
            'recommendation': recommendation,
            'threshold_used': threshold,
            'machine_id': dummy_machine_id,
            'input_features': dummy_readings,
            'timestamp': datetime.utcnow().isoformat(),
            'note': 'This is a dummy prediction using proper feature engineering'
        }

        return jsonify(response), 200

    except FileNotFoundError as e:
        return jsonify({
            'error': f'Raw data not found: {e}. Cannot compute rolling features without historical data.',
            'suggestion': 'Run: python scripts/extract_features.py first'
        }), 500
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'type': type(e).__name__,
            'traceback': traceback.format_exc()
        }), 500


@api_bp.route('/predict/test-features', methods=['POST'])
def test_features():
    """
    Test endpoint to verify feature engineering without making a prediction.

    Use this to debug the feature engineering pipeline.

    Expected JSON:
    {
        "machine_id": "M002",
        "timestamp": "2024-01-15T10:30:00",  # optional
        "features": {
            "temperature_C": 75.2,
            "vibration_mm_s": 2.8,
            "power_consumption_kW": 27.5,
            "rotation_speed_rpm": 350.0,
            "noise_level_dB": 82.0
        }
    }

    Returns:
        JSON with all 46 engineered features
    """
    try:
        data = request.get_json()

        if not data or 'machine_id' not in data or 'features' not in data:
            return jsonify({
                'error': 'Required fields: "machine_id" and "features"'
            }), 400

        machine_id = data['machine_id']
        current_readings = data['features']

        # Parse timestamp if provided
        timestamp = None
        if 'timestamp' in data and data['timestamp']:
            timestamp = datetime.fromisoformat(data['timestamp'].replace('Z', '+00:00'))

        # Build features
        X = build_features_for_prediction(
            machine_id=machine_id,
            timestamp=timestamp,
            current_readings=current_readings
        )

        # Convert to dict for JSON response
        features_dict = X.iloc[0].to_dict()

        # Load model to get expected feature order
        model = get_model()
        expected_features = list(model.feature_names_in_)

        response = {
            'success': True,
            'machine_id': machine_id,
            'timestamp': (timestamp or datetime.utcnow()).isoformat(),
            'features': features_dict,
            'feature_count': len(features_dict),
            'expected_count': len(expected_features),
            'features_match': len(features_dict) == len(expected_features),
            'expected_feature_order': expected_features,
        }

        return jsonify(response), 200

    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'type': type(e).__name__,
            'traceback': traceback.format_exc()
        }), 500
