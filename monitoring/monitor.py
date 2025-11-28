#!/usr/bin/env python3
"""
Monitoring script for predictive maintenance model predictions.

Features:
- Logs prediction distributions
- Detects anomalies in predictions
- Tracks feature drift
- Monitors model performance
- Generates alerts for issues

Usage:
    python monitoring/monitor.py --predictions logs/predictions.jsonl
    python monitoring/monitor.py --analyze --report monitoring/report.txt
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

PREDICTION_LOG_PATH = PROJECT_ROOT / 'logs' / 'predictions.jsonl'
MONITORING_REPORT_PATH = PROJECT_ROOT / 'monitoring' / 'monitoring_report.txt'
ALERTS_PATH = PROJECT_ROOT / 'monitoring' / 'alerts.jsonl'

# Thresholds
ALERT_THRESHOLDS = {
    'high_positive_rate': 0.5,  # Alert if >50% predictions are positive
    'low_positive_rate': 0.01,  # Alert if <1% predictions are positive
    'high_avg_probability': 0.7,  # Alert if avg probability >0.7
    'feature_drift_threshold': 0.05,  # KS test p-value threshold
    'error_rate_threshold': 0.1,  # Alert if error rate >10%
}

# =============================================================================
# PREDICTION LOGGER
# =============================================================================

class PredictionLogger:
    """Logs predictions to JSONL file."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_prediction(
        self,
        features: Dict[str, Any],
        prediction: int,
        probability: float,
        threshold: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a single prediction."""
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'prediction': prediction,
            'probability': float(probability),
            'threshold': float(threshold),
            'features': features,
            'metadata': metadata or {}
        }

        with open(self.log_path, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

    def log_batch_predictions(
        self,
        predictions: List[Dict[str, Any]]
    ):
        """Log batch predictions."""
        with open(self.log_path, 'a') as f:
            for pred in predictions:
                pred['timestamp'] = datetime.utcnow().isoformat()
                f.write(json.dumps(pred) + '\n')


# =============================================================================
# PREDICTION ANALYZER
# =============================================================================

class PredictionAnalyzer:
    """Analyzes logged predictions for patterns and anomalies."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.predictions = self._load_predictions()

    def _load_predictions(self) -> List[Dict[str, Any]]:
        """Load predictions from JSONL file."""
        if not self.log_path.exists():
            logger.warning(f"Prediction log not found: {self.log_path}")
            return []

        predictions = []
        with open(self.log_path, 'r') as f:
            for line in f:
                try:
                    predictions.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse line: {line}")

        logger.info(f"Loaded {len(predictions)} predictions")
        return predictions

    def get_prediction_distribution(self) -> Dict[str, float]:
        """Get distribution of predictions."""
        if not self.predictions:
            return {}

        predictions = [p['prediction'] for p in self.predictions]
        total = len(predictions)
        positive = sum(predictions)
        negative = total - positive

        return {
            'total_predictions': total,
            'positive_predictions': positive,
            'negative_predictions': negative,
            'positive_rate': positive / total if total > 0 else 0,
            'negative_rate': negative / total if total > 0 else 0
        }

    def get_probability_statistics(self) -> Dict[str, float]:
        """Get statistics on prediction probabilities."""
        if not self.predictions:
            return {}

        probabilities = [p['probability'] for p in self.predictions]

        return {
            'mean': np.mean(probabilities),
            'median': np.median(probabilities),
            'std': np.std(probabilities),
            'min': np.min(probabilities),
            'max': np.max(probabilities),
            'p25': np.percentile(probabilities, 25),
            'p75': np.percentile(probabilities, 75),
            'p90': np.percentile(probabilities, 90),
            'p95': np.percentile(probabilities, 95),
            'p99': np.percentile(probabilities, 99)
        }

    def get_confidence_distribution(self) -> Dict[str, int]:
        """Get distribution of confidence levels."""
        if not self.predictions:
            return {}

        probabilities = [p['probability'] for p in self.predictions]
        confidence = {
            'low': 0,
            'medium': 0,
            'high': 0
        }

        for prob in probabilities:
            if prob >= 0.7:
                confidence['high'] += 1
            elif prob >= 0.4:
                confidence['medium'] += 1
            else:
                confidence['low'] += 1

        return confidence

    def get_temporal_trends(self, window_hours: int = 24) -> Dict[str, Any]:
        """Analyze temporal trends in predictions."""
        if not self.predictions:
            return {}

        # Convert to DataFrame
        df = pd.DataFrame(self.predictions)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Sort by timestamp
        df = df.sort_values('timestamp')

        # Calculate rolling statistics
        df['positive_rate_rolling'] = df['prediction'].rolling(window=100, min_periods=1).mean()
        df['avg_probability_rolling'] = df['probability'].rolling(window=100, min_periods=1).mean()

        # Time-based grouping
        df['hour'] = df['timestamp'].dt.hour
        hourly_stats = df.groupby('hour').agg({
            'prediction': 'mean',
            'probability': ['mean', 'std', 'count']
        })

        return {
            'hourly_patterns': hourly_stats.to_dict(),
            'rolling_positive_rate': df['positive_rate_rolling'].iloc[-1] if len(df) > 0 else None,
            'rolling_avg_probability': df['avg_probability_rolling'].iloc[-1] if len(df) > 0 else None
        }

    def detect_anomalies(self) -> List[Dict[str, Any]]:
        """Detect anomalies in predictions."""
        anomalies = []

        # Check prediction distribution
        dist = self.get_prediction_distribution()
        if dist.get('positive_rate', 0) > ALERT_THRESHOLDS['high_positive_rate']:
            anomalies.append({
                'type': 'high_positive_rate',
                'severity': 'warning',
                'message': f"High positive prediction rate: {dist['positive_rate']:.2%}",
                'value': dist['positive_rate']
            })

        if dist.get('positive_rate', 1) < ALERT_THRESHOLDS['low_positive_rate']:
            anomalies.append({
                'type': 'low_positive_rate',
                'severity': 'warning',
                'message': f"Low positive prediction rate: {dist['positive_rate']:.2%}",
                'value': dist['positive_rate']
            })

        # Check probability statistics
        prob_stats = self.get_probability_statistics()
        if prob_stats.get('mean', 0) > ALERT_THRESHOLDS['high_avg_probability']:
            anomalies.append({
                'type': 'high_avg_probability',
                'severity': 'warning',
                'message': f"High average probability: {prob_stats['mean']:.3f}",
                'value': prob_stats['mean']
            })

        # Check for extreme probabilities
        if prob_stats.get('p99', 0) == 1.0:
            num_perfect = sum(1 for p in self.predictions if p['probability'] >= 0.99)
            if num_perfect > len(self.predictions) * 0.1:  # >10% perfect predictions
                anomalies.append({
                    'type': 'too_many_perfect_predictions',
                    'severity': 'critical',
                    'message': f"{num_perfect} predictions with probability >= 0.99 ({num_perfect/len(self.predictions):.1%})",
                    'value': num_perfect
                })

        return anomalies


# =============================================================================
# FEATURE DRIFT DETECTOR
# =============================================================================

class FeatureDriftDetector:
    """Detects distribution shifts in features."""

    def __init__(self, baseline_data: pd.DataFrame, production_data: pd.DataFrame):
        self.baseline_data = baseline_data
        self.production_data = production_data

    def detect_drift(self) -> Dict[str, Any]:
        """Detect feature drift using Kolmogorov-Smirnov test."""
        drift_results = {}

        numeric_cols = self.baseline_data.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if col in self.production_data.columns:
                baseline_values = self.baseline_data[col].dropna()
                production_values = self.production_data[col].dropna()

                if len(baseline_values) > 0 and len(production_values) > 0:
                    # KS test
                    statistic, p_value = stats.ks_2samp(baseline_values, production_values)

                    drifted = p_value < ALERT_THRESHOLDS['feature_drift_threshold']

                    drift_results[col] = {
                        'statistic': float(statistic),
                        'p_value': float(p_value),
                        'drifted': drifted,
                        'baseline_mean': float(baseline_values.mean()),
                        'production_mean': float(production_values.mean()),
                        'baseline_std': float(baseline_values.std()),
                        'production_std': float(production_values.std())
                    }

        # Summary
        num_drifted = sum(1 for v in drift_results.values() if v['drifted'])

        return {
            'features_analyzed': len(drift_results),
            'features_drifted': num_drifted,
            'drift_rate': num_drifted / len(drift_results) if drift_results else 0,
            'details': drift_results
        }


# =============================================================================
# ALERT MANAGER
# =============================================================================

class AlertManager:
    """Manages alerts for monitoring issues."""

    def __init__(self, alerts_path: Path):
        self.alerts_path = alerts_path
        self.alerts_path.parent.mkdir(parents=True, exist_ok=True)

    def create_alert(
        self,
        alert_type: str,
        severity: str,
        message: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Create and log an alert."""
        alert = {
            'timestamp': datetime.utcnow().isoformat(),
            'type': alert_type,
            'severity': severity,
            'message': message,
            'metadata': metadata or {}
        }

        logger.warning(f"ALERT [{severity}]: {message}")

        with open(self.alerts_path, 'a') as f:
            f.write(json.dumps(alert) + '\n')

    def get_recent_alerts(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Get alerts from the last N hours."""
        if not self.alerts_path.exists():
            return []

        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        alerts = []

        with open(self.alerts_path, 'r') as f:
            for line in f:
                try:
                    alert = json.loads(line.strip())
                    alert_time = datetime.fromisoformat(alert['timestamp'])
                    if alert_time >= cutoff_time:
                        alerts.append(alert)
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue

        return alerts


# =============================================================================
# MONITORING REPORT GENERATOR
# =============================================================================

def generate_monitoring_report(
    analyzer: PredictionAnalyzer,
    output_path: Path
):
    """Generate comprehensive monitoring report."""
    report_lines = []

    report_lines.append("=" * 80)
    report_lines.append("PREDICTIVE MAINTENANCE - MONITORING REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Generated: {datetime.utcnow().isoformat()}")
    report_lines.append("")

    # Prediction Distribution
    report_lines.append("PREDICTION DISTRIBUTION")
    report_lines.append("-" * 80)
    dist = analyzer.get_prediction_distribution()
    report_lines.append(f"Total Predictions: {dist.get('total_predictions', 0):,}")
    report_lines.append(f"Positive Predictions: {dist.get('positive_predictions', 0):,} ({dist.get('positive_rate', 0):.2%})")
    report_lines.append(f"Negative Predictions: {dist.get('negative_predictions', 0):,} ({dist.get('negative_rate', 0):.2%})")
    report_lines.append("")

    # Probability Statistics
    report_lines.append("PROBABILITY STATISTICS")
    report_lines.append("-" * 80)
    prob_stats = analyzer.get_probability_statistics()
    for key, value in prob_stats.items():
        report_lines.append(f"{key.capitalize():15s}: {value:.4f}")
    report_lines.append("")

    # Confidence Distribution
    report_lines.append("CONFIDENCE DISTRIBUTION")
    report_lines.append("-" * 80)
    conf_dist = analyzer.get_confidence_distribution()
    total = sum(conf_dist.values())
    for level, count in conf_dist.items():
        pct = count / total * 100 if total > 0 else 0
        report_lines.append(f"{level.capitalize():10s}: {count:6d} ({pct:5.2f}%)")
    report_lines.append("")

    # Anomalies
    report_lines.append("ANOMALY DETECTION")
    report_lines.append("-" * 80)
    anomalies = analyzer.detect_anomalies()
    if anomalies:
        for anomaly in anomalies:
            report_lines.append(f"[{anomaly['severity'].upper()}] {anomaly['message']}")
    else:
        report_lines.append("No anomalies detected")
    report_lines.append("")

    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))

    logger.info(f"Monitoring report saved to: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main monitoring function."""
    parser = argparse.ArgumentParser(description='Monitor predictive maintenance predictions')
    parser.add_argument('--predictions', type=str, default=str(PREDICTION_LOG_PATH),
                        help='Path to predictions JSONL file')
    parser.add_argument('--analyze', action='store_true',
                        help='Analyze predictions and generate report')
    parser.add_argument('--report', type=str, default=str(MONITORING_REPORT_PATH),
                        help='Path to save monitoring report')
    parser.add_argument('--check-alerts', action='store_true',
                        help='Check for recent alerts')
    args = parser.parse_args()

    # Load predictions
    analyzer = PredictionAnalyzer(Path(args.predictions))

    if args.analyze:
        # Generate report
        generate_monitoring_report(analyzer, Path(args.report))

        # Check for anomalies and create alerts
        anomalies = analyzer.detect_anomalies()
        if anomalies:
            alert_manager = AlertManager(ALERTS_PATH)
            for anomaly in anomalies:
                alert_manager.create_alert(
                    alert_type=anomaly['type'],
                    severity=anomaly['severity'],
                    message=anomaly['message'],
                    metadata={'value': anomaly.get('value')}
                )

    if args.check_alerts:
        # Display recent alerts
        alert_manager = AlertManager(ALERTS_PATH)
        recent_alerts = alert_manager.get_recent_alerts(hours=24)

        print("\nRECENT ALERTS (Last 24 hours)")
        print("=" * 80)
        if recent_alerts:
            for alert in recent_alerts:
                print(f"[{alert['timestamp']}] [{alert['severity'].upper()}] {alert['message']}")
        else:
            print("No alerts in the last 24 hours")

    # Summary
    dist = analyzer.get_prediction_distribution()
    prob_stats = analyzer.get_probability_statistics()

    print("\nMONITORING SUMMARY")
    print("=" * 80)
    print(f"Total Predictions: {dist.get('total_predictions', 0):,}")
    print(f"Positive Rate: {dist.get('positive_rate', 0):.2%}")
    print(f"Avg Probability: {prob_stats.get('mean', 0):.3f}")
    print(f"Anomalies Detected: {len(analyzer.detect_anomalies())}")


if __name__ == '__main__':
    main()
