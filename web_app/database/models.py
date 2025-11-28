"""
SQLAlchemy database models.
"""

from datetime import datetime
from .db import db


class Prediction(db.Model):
    """
    Prediction history model.

    Stores all predictions made through the web interface.
    """

    __tablename__ = 'predictions'

    # Primary key
    id = db.Column(db.Integer, primary_key=True)

    # Timestamp
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)

    # Input features (selected key features for display)
    machine_id = db.Column(db.String(50))
    temperature_C = db.Column(db.Float)
    vibration_mm_s = db.Column(db.Float)
    power_consumption_kW = db.Column(db.Float)
    rotation_speed_rpm = db.Column(db.Float)
    noise_level_dB = db.Column(db.Float)

    # Prediction results
    prediction = db.Column(db.Integer, nullable=False)  # 0 or 1
    probability = db.Column(db.Float, nullable=False)  # 0.0 to 1.0
    threshold = db.Column(db.Float, nullable=False)  # Threshold used
    confidence = db.Column(db.String(20))  # low, medium, high

    # Full input JSON (for complete record)
    input_json = db.Column(db.Text)

    # Optional: User session tracking
    session_id = db.Column(db.String(100))

    def __repr__(self):
        return f'<Prediction {self.id}: {self.prediction} (p={self.probability:.3f})>'

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            'id': self.id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'machine_id': self.machine_id,
            'temperature_C': self.temperature_C,
            'vibration_mm_s': self.vibration_mm_s,
            'power_consumption_kW': self.power_consumption_kW,
            'rotation_speed_rpm': self.rotation_speed_rpm,
            'noise_level_dB': self.noise_level_dB,
            'prediction': self.prediction,
            'probability': self.probability,
            'threshold': self.threshold,
            'confidence': self.confidence,
            'prediction_label': 'Fault' if self.prediction == 1 else 'No Fault'
        }
