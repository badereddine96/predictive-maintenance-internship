"""
Health check endpoint.
"""

from flask import jsonify
from . import api_bp
from web_app.models import get_model
from web_app.config import APP_NAME, APP_VERSION, MODEL_PATH


@api_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.

    Returns:
        JSON response with health status
    """
    try:
        # Check if model is loaded
        model = get_model()
        model_loaded = model is not None
        model_status = "loaded" if model_loaded else "not_loaded"
    except Exception as e:
        model_loaded = False
        model_status = f"error: {str(e)}"

    response = {
        'status': 'ok' if model_loaded else 'degraded',
        'app_name': APP_NAME,
        'version': APP_VERSION,
        'model': {
            'status': model_status,
            'path': str(MODEL_PATH),
            'exists': MODEL_PATH.exists()
        }
    }

    status_code = 200 if model_loaded else 503

    return jsonify(response), status_code
