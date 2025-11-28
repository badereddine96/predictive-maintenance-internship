"""
Database package for the web application.
"""

from .db import db, init_db
from .models import Prediction

__all__ = ['db', 'init_db', 'Prediction']
