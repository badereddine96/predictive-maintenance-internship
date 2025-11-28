"""
Prediction history API endpoints.
"""

from flask import jsonify, request
from . import api_bp
from web_app.database import db, Prediction
from web_app.config import PREDICTIONS_PER_PAGE


@api_bp.route('/history', methods=['GET'])
def get_history():
    """
    Get prediction history.

    Query parameters:
        - page: Page number (default: 1)
        - per_page: Items per page (default: 20)
        - prediction: Filter by prediction (0 or 1)

    Returns:
        JSON with paginated prediction history
    """
    try:
        # Get query parameters
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', PREDICTIONS_PER_PAGE, type=int)
        prediction_filter = request.args.get('prediction', type=int)

        # Build query
        query = Prediction.query

        if prediction_filter is not None:
            query = query.filter_by(prediction=prediction_filter)

        # Order by most recent first
        query = query.order_by(Prediction.created_at.desc())

        # Paginate
        pagination = query.paginate(
            page=page,
            per_page=min(per_page, 100),  # Max 100 per page
            error_out=False
        )

        # Convert to dict
        predictions = [p.to_dict() for p in pagination.items]

        response = {
            'predictions': predictions,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': pagination.total,
                'pages': pagination.pages,
                'has_prev': pagination.has_prev,
                'has_next': pagination.has_next
            }
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({
            'error': str(e),
            'type': type(e).__name__
        }), 500


@api_bp.route('/history/<int:prediction_id>', methods=['GET'])
def get_prediction(prediction_id):
    """
    Get a specific prediction by ID.

    Args:
        prediction_id: Prediction ID

    Returns:
        JSON with prediction details
    """
    try:
        prediction = Prediction.query.get_or_404(prediction_id)
        return jsonify(prediction.to_dict()), 200
    except Exception as e:
        return jsonify({
            'error': str(e),
            'type': type(e).__name__
        }), 404


@api_bp.route('/history/stats', methods=['GET'])
def get_stats():
    """
    Get prediction statistics.

    Returns:
        JSON with statistics
    """
    try:
        total_predictions = Prediction.query.count()
        fault_predictions = Prediction.query.filter_by(prediction=1).count()
        no_fault_predictions = Prediction.query.filter_by(prediction=0).count()

        avg_probability = db.session.query(
            db.func.avg(Prediction.probability)
        ).scalar() or 0.0

        recent_predictions = Prediction.query.order_by(
            Prediction.created_at.desc()
        ).limit(10).all()

        stats = {
            'total_predictions': total_predictions,
            'fault_predictions': fault_predictions,
            'no_fault_predictions': no_fault_predictions,
            'fault_rate': fault_predictions / total_predictions if total_predictions > 0 else 0.0,
            'average_probability': float(avg_probability),
            'recent_predictions': [p.to_dict() for p in recent_predictions]
        }

        return jsonify(stats), 200

    except Exception as e:
        return jsonify({
            'error': str(e),
            'type': type(e).__name__
        }), 500
