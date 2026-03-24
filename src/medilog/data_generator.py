"""
data_generator.py
-----------------
Generates realistic mock medical device log data for testing and demonstration.
Simulates logs from devices like ECG monitors, infusion pumps, and ventilators.
"""

import random
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


DEVICE_TYPES = ["ECG_MONITOR", "INFUSION_PUMP", "VENTILATOR", "PULSE_OXIMETER", "BP_MONITOR"]

NORMAL_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "ECG_MONITOR":     {"heart_rate": (60, 100),  "signal_quality": (80, 100), "battery": (20, 100)},
    "INFUSION_PUMP":   {"flow_rate":  (1, 500),   "pressure": (10, 300),       "battery": (20, 100)},
    "VENTILATOR":      {"tidal_volume": (300, 700),"pressure": (10, 40),        "battery": (20, 100)},
    "PULSE_OXIMETER":  {"spo2": (95, 100),         "heart_rate": (60, 100),     "battery": (20, 100)},
    "BP_MONITOR":      {"systolic": (90, 140),      "diastolic": (60, 90),       "battery": (20, 100)},
}

STATUS_CODES = ["OK", "OK", "OK", "OK", "WARNING", "ERROR"]  # weighted toward OK


def generate_logs(
    n_records: int = 500,
    anomaly_fraction: float = 0.08,
    seed: Optional[int] = 42,
    start_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Generate a DataFrame of mock medical device logs.

    Args:
        n_records:        Total number of log entries to generate.
        anomaly_fraction: Fraction of records that will contain anomalous readings.
        seed:             Random seed for reproducibility.
        start_time:       Start timestamp for the log window (defaults to 24h ago).

    Returns:
        pd.DataFrame with columns: timestamp, device_id, device_type,
        metric_name, metric_value, unit, status, firmware_version.
    """
    if seed is not None:
        random.seed(seed)

    if start_time is None:
        start_time = datetime.now() - timedelta(hours=24)

    records = []
    n_anomalies = int(n_records * anomaly_fraction)
    anomaly_indices = set(random.sample(range(n_records), n_anomalies))

    device_ids = {dtype: f"{dtype[:3]}-{str(i).zfill(3)}"
                  for i, dtype in enumerate(DEVICE_TYPES, start=1)}

    for i in range(n_records):
        device_type = random.choice(DEVICE_TYPES)
        device_id   = device_ids[device_type]
        metrics     = NORMAL_RANGES[device_type]
        metric_name = random.choice(list(metrics.keys()))
        low, high   = metrics[metric_name]
        is_anomaly  = i in anomaly_indices

        if is_anomaly:
            # Push value well outside normal range
            if random.random() < 0.5:
                metric_value = round(random.uniform(high * 1.3, high * 2.0), 2)
            else:
                metric_value = round(random.uniform(low * 0.1, low * 0.5), 2)
            status = random.choice(["WARNING", "ERROR"])
        else:
            metric_value = round(random.uniform(low, high), 2)
            status       = random.choice(STATUS_CODES)

        unit_map = {
            "heart_rate": "bpm", "signal_quality": "%", "battery": "%",
            "flow_rate": "mL/hr", "pressure": "mmHg", "tidal_volume": "mL",
            "spo2": "%", "systolic": "mmHg", "diastolic": "mmHg",
        }

        timestamp = start_time + timedelta(seconds=i * random.randint(5, 300))

        records.append({
            "timestamp":        timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "device_id":        device_id,
            "device_type":      device_type,
            "metric_name":      metric_name,
            "metric_value":     metric_value,
            "unit":             unit_map.get(metric_name, "units"),
            "status":           status,
            "firmware_version": f"v{random.randint(1, 3)}.{random.randint(0, 9)}.{random.randint(0, 9)}",
        })

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df
