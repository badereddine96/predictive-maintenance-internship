"""
Production feature engineering pipeline for real-time predictions.

This module reconstructs the exact same 46-feature schema used during training,
ensuring that inference uses the same feature engineering as the training pipeline.

Key Features:
- Loads historical sensor data for rolling window computation
- Computes rolling means/stds (windows: 3, 5, 10)
- Merges environmental and machine metadata
- Returns a single row with all 46 features in correct order
"""

import warnings
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')


class PredictionFeatureBuilder:
    """
    Feature engineering for real-time predictions.

    This class ensures that prediction-time feature engineering
    matches the training pipeline exactly.
    """

    def __init__(self, raw_data_dir: Path):
        """
        Initialize the feature builder.

        Args:
            raw_data_dir: Path to directory containing raw CSV files
        """
        self.raw_data_dir = Path(raw_data_dir)
        self._sensor_data_cache = None
        self._env_data_cache = None
        self._machine_metadata_cache = None

        # Expected feature names (must match training exactly)
        self.expected_features = [
            'machine_id',
            'temperature_C',
            'vibration_mm_s',
            'power_consumption_kW',
            'rotation_speed_rpm',
            'noise_level_dB',
            'temperature_C_rolling_mean_3',
            'temperature_C_rolling_std_3',
            'temperature_C_rolling_mean_5',
            'temperature_C_rolling_std_5',
            'temperature_C_rolling_mean_10',
            'temperature_C_rolling_std_10',
            'vibration_mm_s_rolling_mean_3',
            'vibration_mm_s_rolling_std_3',
            'vibration_mm_s_rolling_mean_5',
            'vibration_mm_s_rolling_std_5',
            'vibration_mm_s_rolling_mean_10',
            'vibration_mm_s_rolling_std_10',
            'power_consumption_kW_rolling_mean_3',
            'power_consumption_kW_rolling_std_3',
            'power_consumption_kW_rolling_mean_5',
            'power_consumption_kW_rolling_std_5',
            'power_consumption_kW_rolling_mean_10',
            'power_consumption_kW_rolling_std_10',
            'rotation_speed_rpm_rolling_mean_3',
            'rotation_speed_rpm_rolling_std_3',
            'rotation_speed_rpm_rolling_mean_5',
            'rotation_speed_rpm_rolling_std_5',
            'rotation_speed_rpm_rolling_mean_10',
            'rotation_speed_rpm_rolling_std_10',
            'noise_level_dB_rolling_mean_3',
            'noise_level_dB_rolling_std_3',
            'noise_level_dB_rolling_mean_5',
            'noise_level_dB_rolling_std_5',
            'noise_level_dB_rolling_mean_10',
            'noise_level_dB_rolling_std_10',
            'AmbientTemp_C',
            'Humidity_pct',
            'AirPressure_mbar',
            'DustLevel_mg_m3',
            'MachineName',
            'Type',
            'Manufacturer',
            'Model',
            'MaxSpeed_units_per_min',
            'NominalPower_kW',
        ]

        # Sensor columns for rolling window computation
        self.sensor_columns = [
            'temperature_C',
            'vibration_mm_s',
            'power_consumption_kW',
            'rotation_speed_rpm',
            'noise_level_dB',
        ]

    def _load_sensor_telemetry(self) -> pd.DataFrame:
        """Load and cache sensor telemetry data."""
        if self._sensor_data_cache is not None:
            return self._sensor_data_cache

        sensor_path = self.raw_data_dir / 'sensor_telemetry.csv'
        if not sensor_path.exists():
            raise FileNotFoundError(f"Sensor telemetry not found: {sensor_path}")

        df = pd.read_csv(sensor_path)

        # Standardize column names
        if 'MachineID' in df.columns:
            df = df.rename(columns={'MachineID': 'machine_id'})
        if 'Timestamp' in df.columns:
            df = df.rename(columns={'Timestamp': 'timestamp'})

        # Standardize machine_id format
        df['machine_id'] = df['machine_id'].astype(str).str.upper().str.strip()

        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])

        # Sort by machine and time
        df = df.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

        # Deduplicate
        df = df.drop_duplicates()

        self._sensor_data_cache = df
        return df

    def _load_environmental_conditions(self) -> Optional[pd.DataFrame]:
        """Load environmental conditions data."""
        if self._env_data_cache is not None:
            return self._env_data_cache

        env_path = self.raw_data_dir / 'environmental_conditions.csv'
        if not env_path.exists():
            return None

        df = pd.read_csv(env_path)

        # Standardize columns
        if 'Timestamp' in df.columns:
            df = df.rename(columns={'Timestamp': 'timestamp'})

        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])

        # Deduplicate
        df = df.drop_duplicates()

        self._env_data_cache = df
        return df

    def _load_machine_metadata(self) -> Optional[pd.DataFrame]:
        """Load machine metadata."""
        if self._machine_metadata_cache is not None:
            return self._machine_metadata_cache

        machine_path = self.raw_data_dir / 'machine_metadata.csv'
        if not machine_path.exists():
            return None

        df = pd.read_csv(machine_path)

        # Standardize columns
        if 'MachineID' in df.columns:
            df = df.rename(columns={'MachineID': 'machine_id'})

        # Standardize machine_id format
        df['machine_id'] = df['machine_id'].astype(str).str.upper().str.strip()

        # Drop timestamp-related columns
        time_cols = [c for c in df.columns if 'Date' in c or 'Time' in c or 'timestamp' in c.lower()]
        df = df.drop(columns=time_cols, errors='ignore')

        # Deduplicate
        df = df.drop_duplicates()

        self._machine_metadata_cache = df
        return df

    def _get_historical_window(
        self,
        machine_id: str,
        target_timestamp: pd.Timestamp,
        window_hours: int = 24
    ) -> pd.DataFrame:
        """
        Get historical sensor data window for a machine.

        Args:
            machine_id: Machine identifier
            target_timestamp: Target prediction timestamp
            window_hours: Hours of historical data to fetch

        Returns:
            DataFrame with historical sensor readings
        """
        sensor_data = self._load_sensor_telemetry()

        # Filter by machine
        machine_data = sensor_data[sensor_data['machine_id'] == machine_id].copy()

        if len(machine_data) == 0:
            raise ValueError(f"No historical data found for machine: {machine_id}")

        # Get window of data up to target timestamp
        start_time = target_timestamp - timedelta(hours=window_hours)
        window_data = machine_data[
            (machine_data['timestamp'] >= start_time) &
            (machine_data['timestamp'] <= target_timestamp)
        ].copy()

        if len(window_data) < 10:
            # Not enough data for rolling windows, extend the window
            window_data = machine_data[
                machine_data['timestamp'] <= target_timestamp
            ].tail(50).copy()

        return window_data

    def _compute_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling window features.

        This must match extract_features.py exactly:
        - Rolling mean/std for windows [3, 5, 10]
        - Per-machine computation
        - min_periods=1 to avoid NaN
        """
        if len(df) == 0:
            return df

        # Ensure sorted
        df = df.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

        windows = [3, 5, 10]

        for sensor in self.sensor_columns:
            if sensor not in df.columns:
                continue

            for window in windows:
                # Rolling mean
                col_mean = f'{sensor}_rolling_mean_{window}'
                df[col_mean] = (
                    df.groupby('machine_id')[sensor]
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(0, drop=True)
                )
                df[col_mean] = df[col_mean].astype(np.float32)

                # Rolling std
                col_std = f'{sensor}_rolling_std_{window}'
                df[col_std] = (
                    df.groupby('machine_id')[sensor]
                    .rolling(window=window, min_periods=1)
                    .std()
                    .reset_index(0, drop=True)
                )
                df[col_std] = df[col_std].astype(np.float32)

        return df

    def _merge_environmental_data(
        self,
        df: pd.DataFrame,
        target_timestamp: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Merge environmental conditions.

        Uses nearest timestamp match since environmental data is global.
        """
        env_data = self._load_environmental_conditions()

        if env_data is None or len(env_data) == 0:
            # Fill with defaults if no environmental data
            df['AmbientTemp_C'] = 20.0
            df['Humidity_pct'] = 50.0
            df['AirPressure_mbar'] = 1013.25
            df['DustLevel_mg_m3'] = 50.0
            return df

        # Find nearest environmental reading
        env_data['time_diff'] = abs(env_data['timestamp'] - target_timestamp)
        nearest_env = env_data.loc[env_data['time_diff'].idxmin()]

        # Add environmental features
        df['AmbientTemp_C'] = nearest_env.get('AmbientTemp_C', 20.0)
        df['Humidity_pct'] = nearest_env.get('Humidity_pct', 50.0)
        df['AirPressure_mbar'] = nearest_env.get('AirPressure_mbar', 1013.25)
        df['DustLevel_mg_m3'] = nearest_env.get('DustLevel_mg_m3', 50.0)

        return df

    def _merge_machine_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge machine metadata."""
        machine_metadata = self._load_machine_metadata()

        if machine_metadata is None or len(machine_metadata) == 0:
            # Fill with defaults
            df['MachineName'] = df['machine_id']
            df['Type'] = 'Unknown'
            df['Manufacturer'] = 'Unknown'
            df['Model'] = 'Unknown'
            df['MaxSpeed_units_per_min'] = 1000.0
            df['NominalPower_kW'] = 50.0
            return df

        # Merge on machine_id
        df = df.merge(
            machine_metadata,
            on='machine_id',
            how='left',
            suffixes=('', '_meta')
        )

        # Fill missing metadata
        if 'MachineName' not in df.columns:
            df['MachineName'] = df['machine_id']
        if 'Type' not in df.columns:
            df['Type'] = 'Unknown'
        if 'Manufacturer' not in df.columns:
            df['Manufacturer'] = 'Unknown'
        if 'Model' not in df.columns:
            df['Model'] = 'Unknown'
        if 'MaxSpeed_units_per_min' not in df.columns:
            df['MaxSpeed_units_per_min'] = 1000.0
        if 'NominalPower_kW' not in df.columns:
            df['NominalPower_kW'] = 50.0

        return df

    def build_features(
        self,
        machine_id: str,
        timestamp: Optional[datetime] = None,
        current_readings: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Build complete feature set for a single prediction.

        Args:
            machine_id: Machine identifier (e.g., 'M002')
            timestamp: Prediction timestamp (default: now)
            current_readings: Optional dict with current sensor readings
                            If provided, appends to historical data

        Returns:
            DataFrame with single row containing all 46 features
        """
        if timestamp is None:
            timestamp = datetime.now()

        target_timestamp = pd.Timestamp(timestamp)
        machine_id = str(machine_id).upper().strip()

        # 1. Get historical sensor data for rolling windows
        historical_data = self._get_historical_window(machine_id, target_timestamp)

        # 2. If current readings provided, append them
        if current_readings:
            current_row = {
                'machine_id': machine_id,
                'timestamp': target_timestamp,
                **current_readings
            }
            current_df = pd.DataFrame([current_row])
            historical_data = pd.concat([historical_data, current_df], ignore_index=True)
            historical_data = historical_data.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

        # 3. Compute rolling features on historical + current data
        df_with_rolling = self._compute_rolling_features(historical_data)

        # 4. Get the latest row (the one we want to predict)
        latest_row = df_with_rolling.iloc[[-1]].copy()

        # 5. Merge environmental data
        latest_row = self._merge_environmental_data(latest_row, target_timestamp)

        # 6. Merge machine metadata
        latest_row = self._merge_machine_metadata(latest_row)

        # 7. Select only the expected features in correct order
        final_features = latest_row[self.expected_features].copy()

        # 8. Fill any remaining NaN values
        for col in final_features.columns:
            if final_features[col].dtype in [np.float32, np.float64]:
                # Fill numeric NaN with rolling window mean
                if 'rolling' in col:
                    # For rolling features, use the raw feature value
                    base_feature = col.split('_rolling')[0]
                    if base_feature in final_features.columns:
                        final_features[col].fillna(final_features[base_feature], inplace=True)
                final_features[col].fillna(0.0, inplace=True)
            else:
                final_features[col].fillna('Unknown', inplace=True)

        return final_features

    def validate_features(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Validate that the feature DataFrame is ready for model inference.

        Returns:
            (is_valid, error_message)
        """
        if len(df) != 1:
            return False, f"Expected 1 row, got {len(df)}"

        missing_cols = set(self.expected_features) - set(df.columns)
        if missing_cols:
            return False, f"Missing columns: {missing_cols}"

        extra_cols = set(df.columns) - set(self.expected_features)
        if extra_cols:
            return False, f"Extra columns: {extra_cols}"

        # Check for NaN values
        nan_cols = df.columns[df.isna().any()].tolist()
        if nan_cols:
            return False, f"NaN values in columns: {nan_cols}"

        return True, "OK"


def build_features_for_prediction(
    machine_id: str,
    timestamp: Optional[datetime] = None,
    current_readings: Optional[Dict[str, float]] = None,
    raw_data_dir: Optional[Path] = None
) -> pd.DataFrame:
    """
    Convenience function to build features for a single prediction.

    Args:
        machine_id: Machine identifier
        timestamp: Prediction timestamp (default: now)
        current_readings: Optional current sensor readings
        raw_data_dir: Path to raw data directory

    Returns:
        DataFrame with single row containing all 46 features

    Example:
        >>> readings = {
        ...     'temperature_C': 75.2,
        ...     'vibration_mm_s': 2.8,
        ...     'power_consumption_kW': 27.5,
        ...     'rotation_speed_rpm': 350.0,
        ...     'noise_level_dB': 82.0
        ... }
        >>> features = build_features_for_prediction(
        ...     machine_id='M002',
        ...     current_readings=readings
        ... )
        >>> print(features.shape)  # (1, 46)
    """
    if raw_data_dir is None:
        # Default to project root / data / raw
        from web_app.config import PROJECT_ROOT
        raw_data_dir = PROJECT_ROOT / 'data' / 'raw'

    builder = PredictionFeatureBuilder(raw_data_dir)
    features = builder.build_features(machine_id, timestamp, current_readings)

    # Validate
    is_valid, error_msg = builder.validate_features(features)
    if not is_valid:
        raise ValueError(f"Feature validation failed: {error_msg}")

    return features
