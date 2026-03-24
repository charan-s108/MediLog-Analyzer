"""
detector.py
-----------
Anomaly detection engine for medical device logs.
Uses scikit-learn's Isolation Forest algorithm to identify
statistically unusual metric readings per device type.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DetectionResult:
    """
    Holds the output of an anomaly detection run.

    Attributes:
        df:               Full DataFrame with an added 'anomaly' boolean column.
        anomalies:        Subset DataFrame containing only anomalous rows.
        total_records:    Total number of records analyzed.
        anomaly_count:    Number of anomalies detected.
        anomaly_rate:     Fraction of records flagged as anomalous.
        per_device_stats: Dict mapping device_type → anomaly count.
    """
    df:               pd.DataFrame
    anomalies:        pd.DataFrame
    total_records:    int
    anomaly_count:    int
    anomaly_rate:     float
    per_device_stats: dict[str, int] = field(default_factory=dict)


class AnomalyDetector:
    """
    Detects anomalies in medical device log data using Isolation Forest.

    Isolation Forest is an unsupervised algorithm well-suited for anomaly
    detection on tabular data — it isolates outliers rather than profiling
    normal data, making it effective on the skewed distributions typical
    of medical device readings.

    Args:
        contamination: Expected fraction of anomalies in the dataset (0.0–0.5).
        random_state:  Seed for reproducibility.

    Example:
        >>> detector = AnomalyDetector(contamination=0.08)
        >>> result = detector.detect(df)
        >>> print(result.anomaly_count)
    """

    def __init__(
        self,
        contamination: float = 0.08,
        random_state: int = 42,
    ) -> None:
        if not 0 < contamination < 0.5:
            raise ValueError("contamination must be between 0 and 0.5 (exclusive).")
        self.contamination = contamination
        self.random_state  = random_state
        self._model: Optional[IsolationForest] = None
        self._label_encoder = LabelEncoder()

    def detect(self, df: pd.DataFrame) -> DetectionResult:
        """
        Run anomaly detection on a parsed log DataFrame.

        Args:
            df: Validated DataFrame from LogParser. Must contain
                'metric_value', 'device_type', 'metric_name' columns.

        Returns:
            DetectionResult with annotated DataFrame and summary statistics.

        Raises:
            ValueError: If DataFrame is empty or missing required columns.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        required = {"metric_value", "device_type", "metric_name"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")

        df = df.copy()

        # Feature engineering: encode categoricals numerically
        df["device_type_enc"] = self._label_encoder.fit_transform(df["device_type"])
        df["metric_name_enc"] = LabelEncoder().fit_transform(df["metric_name"])

        # Hour-of-day as a cyclical feature
        if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["hour"] = df["timestamp"].dt.hour
        else:
            df["hour"] = 0

        features = df[["metric_value", "device_type_enc", "metric_name_enc", "hour"]].values

        # Fit and predict
        self._model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
        )
        predictions = self._model.fit_predict(features)

        # Isolation Forest returns -1 for anomalies, 1 for normal
        df["anomaly"]       = predictions == -1
        df["anomaly_score"] = self._model.decision_function(features)

        # Drop temporary encoded columns from output
        df = df.drop(columns=["device_type_enc", "metric_name_enc", "hour"])

        anomalies    = df[df["anomaly"]].copy()
        total        = len(df)
        count        = len(anomalies)
        rate         = round(count / total, 4) if total > 0 else 0.0

        per_device = (
            anomalies.groupby("device_type")
            .size()
            .to_dict()
        )

        return DetectionResult(
            df=df,
            anomalies=anomalies,
            total_records=total,
            anomaly_count=count,
            anomaly_rate=rate,
            per_device_stats=per_device,
        )
