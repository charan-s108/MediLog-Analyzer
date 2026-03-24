"""
MediLog Analyzer
----------------
Patient log monitoring and anomaly detection for medical devices.

Public API:
    LogParser       — parse and validate log CSV files or DataFrames
    AnomalyDetector — detect anomalies using Isolation Forest
    ReportGenerator — generate PDF and HTML diagnostic reports
    generate_logs   — generate mock medical device log data
"""

from medilog.parser import LogParser, LogParseError
from medilog.detector import AnomalyDetector, DetectionResult
from medilog.reporter import ReportGenerator
from medilog.data_generator import generate_logs

__version__ = "1.0.0"
__author__  = "Charan S"

__all__ = [
    "LogParser",
    "LogParseError",
    "AnomalyDetector",
    "DetectionResult",
    "ReportGenerator",
    "generate_logs",
]
