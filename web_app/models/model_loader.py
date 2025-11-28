"""
Singleton model loader for the web application.

Loads the trained model once at startup and reuses it for all predictions.
"""

import sys
from pathlib import Path
from typing import Any, Optional

import joblib

# Add parent directory to path to import from src/
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from web_app.config import MODEL_PATH


class ModelLoader:
    """
    Singleton class to load and cache the ML model.

    Ensures model is loaded only once for efficiency.
    """

    _instance: Optional['ModelLoader'] = None
    _model: Optional[Any] = None

    def __new__(cls):
        """Singleton pattern: return existing instance or create new one."""
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load_model(self) -> Any:
        """
        Load the trained model from disk.

        Returns:
            Loaded sklearn pipeline

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        if self._model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model not found at: {MODEL_PATH}\n"
                    f"Train the model first: python scripts/train_model.py"
                )

            print(f"Loading model from: {MODEL_PATH}")
            self._model = joblib.load(MODEL_PATH)
            print("✓ Model loaded successfully")

        return self._model

    def get_model(self) -> Any:
        """
        Get the loaded model (loads if not already loaded).

        Returns:
            Loaded sklearn pipeline
        """
        if self._model is None:
            return self.load_model()
        return self._model


# Global function to get model instance
def get_model() -> Any:
    """
    Get the singleton model instance.

    Returns:
        Loaded sklearn pipeline
    """
    loader = ModelLoader()
    return loader.get_model()
