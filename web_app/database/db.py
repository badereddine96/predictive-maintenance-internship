"""
Database initialization and configuration.
"""

from flask_sqlalchemy import SQLAlchemy

# SQLAlchemy instance (will be initialized in app.py)
db = SQLAlchemy()


def init_db(app):
    """
    Initialize database with Flask app.

    Args:
        app: Flask application instance
    """
    db.init_app(app)

    with app.app_context():
        # Import models to register them
        from . import models

        # Create all tables
        db.create_all()
        print("✓ Database initialized")
