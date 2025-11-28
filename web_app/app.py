#!/usr/bin/env python3
"""
Predictive Maintenance Web Application.

A Flask web application for equipment fault prediction.

Usage:
    python web_app/app.py

    Or with custom settings:
    FLASK_DEBUG=False python web_app/app.py
"""

import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_cors import CORS

from web_app import config
from web_app.database import db, init_db, Prediction
from web_app.models import get_model
from web_app.api import api_bp
from web_app.utils import validate_features


def create_app():
    """
    Application factory for Flask app.

    Returns:
        Configured Flask application
    """
    app = Flask(__name__)

    # Load configuration
    app.config.from_object(config)

    # Initialize extensions
    CORS(app)  # Enable CORS for API endpoints
    init_db(app)  # Initialize database

    # Register blueprints
    app.register_blueprint(api_bp)

    # Load model at startup
    try:
        model = get_model()
        print(f"✓ Model loaded: {type(model).__name__}")
    except Exception as e:
        print(f"⚠ Warning: Could not load model: {e}")

    # ========================================================================
    # WEB ROUTES (HTML pages)
    # ========================================================================

    @app.route('/')
    def index():
        """Landing page."""
        # Get recent stats
        total_predictions = Prediction.query.count()
        recent_predictions = Prediction.query.order_by(
            Prediction.created_at.desc()
        ).limit(5).all()

        return render_template(
            'index.html',
            total_predictions=total_predictions,
            recent_predictions=recent_predictions
        )

    @app.route('/predict', methods=['GET', 'POST'])
    def predict_page():
        """Prediction form page with proper feature engineering."""
        if request.method == 'POST':
            # Get form data
            try:
                machine_id = request.form.get('machine_id', 'M001').strip().upper()

                current_readings = {
                    'temperature_C': float(request.form.get('temperature_C', 0)),
                    'vibration_mm_s': float(request.form.get('vibration_mm_s', 0)),
                    'power_consumption_kW': float(request.form.get('power_consumption_kW', 0)),
                    'rotation_speed_rpm': float(request.form.get('rotation_speed_rpm', 0)),
                    'noise_level_dB': float(request.form.get('noise_level_dB', 0)),
                }

                threshold = float(request.form.get('threshold', config.DEFAULT_THRESHOLD))

                # Validate raw sensor readings
                required_sensors = ['temperature_C', 'vibration_mm_s', 'power_consumption_kW',
                                   'rotation_speed_rpm', 'noise_level_dB']
                missing = [s for s in required_sensors if s not in current_readings or current_readings[s] == 0]

                if missing:
                    flash(f'Please provide values for: {", ".join(missing)}', 'error')
                    return render_template('predict.html',
                                         machine_id=machine_id,
                                         features=current_readings)

                # Build complete feature set with proper feature engineering
                from web_app.feature_engineering import build_features_for_prediction

                X = build_features_for_prediction(
                    machine_id=machine_id,
                    current_readings=current_readings
                )

                # Make prediction
                model = get_model()
                y_proba = model.predict_proba(X)[:, 1][0]
                y_pred = int(y_proba >= threshold)

                # Save to database
                from web_app.api.predict import get_confidence_level, get_recommendation
                import json

                confidence = get_confidence_level(y_proba)
                recommendation = get_recommendation(y_proba)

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
                        'features': current_readings
                    })
                )

                db.session.add(prediction_record)
                db.session.commit()

                # Show results
                flash(f'Prediction complete! Result: {"Fault" if y_pred == 1 else "No Fault"}', 'success')

                return render_template(
                    'predict.html',
                    machine_id=machine_id,
                    features=current_readings,
                    result={
                        'prediction': y_pred,
                        'prediction_label': 'Fault' if y_pred == 1 else 'No Fault',
                        'probability': y_proba,
                        'confidence': confidence,
                        'recommendation': recommendation,
                        'threshold': threshold,
                        'prediction_id': prediction_record.id
                    }
                )

            except FileNotFoundError as e:
                flash(f'Raw sensor data not found: {e}. Please ensure data/raw/sensor_telemetry.csv exists.', 'error')
                return render_template('predict.html', machine_id='M001')
            except ValueError as e:
                flash(f'Invalid input: {e}', 'error')
                return render_template('predict.html', machine_id='M001')
            except Exception as e:
                flash(f'Error during prediction: {e}', 'error')
                import traceback
                print(traceback.format_exc())
                return render_template('predict.html', machine_id='M001')

        # GET request - show form
        return render_template('predict.html')

    @app.route('/history')
    def history_page():
        """Prediction history page."""
        page = request.args.get('page', 1, type=int)
        per_page = config.PREDICTIONS_PER_PAGE

        # Get predictions
        pagination = Prediction.query.order_by(
            Prediction.created_at.desc()
        ).paginate(
            page=page,
            per_page=per_page,
            error_out=False
        )

        return render_template(
            'history.html',
            predictions=pagination.items,
            pagination=pagination
        )

    @app.route('/history/<int:prediction_id>')
    def prediction_detail(prediction_id):
        """Prediction detail page."""
        prediction = Prediction.query.get_or_404(prediction_id)

        import json
        try:
            input_features = json.loads(prediction.input_json) if prediction.input_json else {}
        except:
            input_features = {}

        return render_template(
            'prediction_detail.html',
            prediction=prediction,
            input_features=input_features
        )

    # ========================================================================
    # ERROR HANDLERS
    # ========================================================================

    @app.errorhandler(404)
    def not_found(error):
        """404 error handler."""
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Not found'}), 404
        return render_template('404.html'), 404

    @app.errorhandler(500)
    def internal_error(error):
        """500 error handler."""
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Internal server error'}), 500
        return render_template('500.html'), 500

    return app


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    app = create_app()

    # Get host and port from environment
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', 5000))

    print("\n" + "=" * 80)
    print("PREDICTIVE MAINTENANCE WEB APPLICATION")
    print("=" * 80)
    print(f"Starting server at http://{host}:{port}")
    print(f"Debug mode: {app.config['DEBUG']}")
    print("=" * 80)
    print("\nAvailable endpoints:")
    print(f"  • Web Interface: http://localhost:{port}/")
    print(f"  • Prediction Form: http://localhost:{port}/predict")
    print(f"  • History: http://localhost:{port}/history")
    print(f"  • API Health: http://localhost:{port}/api/health")
    print(f"  • API Predict: http://localhost:{port}/api/predict (POST)")
    print(f"  • API Dummy: http://localhost:{port}/api/predict/dummy")
    print("=" * 80 + "\n")

    # Run the application
    app.run(
        host=host,
        port=port,
        debug=app.config['DEBUG']
    )
