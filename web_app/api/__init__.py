"""
API endpoints package.
"""

from flask import Blueprint

# Create blueprints
api_bp = Blueprint('api', __name__, url_prefix='/api')

# Import routes to register them
from . import health, predict, history

__all__ = ['api_bp']
