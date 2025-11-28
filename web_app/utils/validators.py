"""
Input validation utilities.
"""

from typing import Dict, Any, Tuple, List


# Required features (minimum set for prediction)
REQUIRED_FEATURES = [
    'temperature_C',
    'vibration_mm_s',
    'power_consumption_kW',
    'rotation_speed_rpm',
    'noise_level_dB'
]

# Feature validation ranges
FEATURE_RANGES = {
    'temperature_C': (-50, 200),
    'vibration_mm_s': (0, 50),
    'power_consumption_kW': (0, 1000),
    'rotation_speed_rpm': (0, 10000),
    'noise_level_dB': (0, 200),
    'AmbientTemp_C': (-50, 100),
    'Humidity_pct': (0, 100),
    'AirPressure_mbar': (900, 1100),
    'DustLevel_mg_m3': (0, 100)
}


def validate_features(features: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate input features.

    Args:
        features: Dictionary of feature values

    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []

    # Check required features
    for feature in REQUIRED_FEATURES:
        if feature not in features:
            errors.append(f"Missing required feature: {feature}")
        elif features[feature] is None:
            errors.append(f"Feature cannot be None: {feature}")

    # Validate ranges
    for feature, value in features.items():
        if feature in FEATURE_RANGES and value is not None:
            min_val, max_val = FEATURE_RANGES[feature]
            try:
                value_float = float(value)
                if not (min_val <= value_float <= max_val):
                    errors.append(
                        f"{feature} out of range [{min_val}, {max_val}]: {value_float}"
                    )
            except (ValueError, TypeError):
                errors.append(f"{feature} must be a number, got: {value}")

    is_valid = len(errors) == 0
    return is_valid, errors
