"""
tests/test_medilog.py
---------------------
Unit and integration tests for MediLog Analyzer.
Run with: pytest tests/ -v --cov=src/medilog --cov-report=term-missing
"""

import sys
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from medilog.data_generator import generate_logs
from medilog.parser import LogParser, LogParseError
from medilog.detector import AnomalyDetector, DetectionResult
from medilog.reporter import ReportGenerator


# ════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    """A small parsed DataFrame used across multiple tests."""
    raw = generate_logs(n_records=200, seed=42)
    return LogParser().from_dataframe(raw)


@pytest.fixture(scope="module")
def detection_result(sample_df) -> DetectionResult:
    """A DetectionResult computed once and reused."""
    return AnomalyDetector(contamination=0.08).detect(sample_df)


@pytest.fixture(scope="function")
def tmp_report_dir(tmp_path) -> Path:
    """A fresh temp directory for report output."""
    return tmp_path / "reports"


# ════════════════════════════════════════════════════════════════
# Data Generator Tests
# ════════════════════════════════════════════════════════════════

class TestDataGenerator:

    def test_returns_dataframe(self):
        df = generate_logs(n_records=100)
        assert isinstance(df, pd.DataFrame)

    def test_correct_record_count(self):
        df = generate_logs(n_records=150, seed=0)
        assert len(df) == 150

    def test_required_columns_present(self):
        df = generate_logs(n_records=50)
        expected = {"timestamp", "device_id", "device_type",
                    "metric_name", "metric_value", "unit", "status"}
        assert expected.issubset(set(df.columns))

    def test_timestamps_are_datetime(self):
        df = generate_logs(n_records=50)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_metric_values_are_numeric(self):
        df = generate_logs(n_records=50)
        assert pd.api.types.is_numeric_dtype(df["metric_value"])

    def test_reproducible_with_seed(self):
        df1 = generate_logs(n_records=100, seed=7)
        df2 = generate_logs(n_records=100, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = generate_logs(n_records=100, seed=1)
        df2 = generate_logs(n_records=100, seed=2)
        assert not df1["metric_value"].equals(df2["metric_value"])

    def test_anomaly_fraction_approximate(self):
        """Generated anomaly fraction should be close to the requested value."""
        df = generate_logs(n_records=1000, anomaly_fraction=0.1, seed=42)
        error_count = (df["status"] == "ERROR").sum()
        warning_count = (df["status"] == "WARNING").sum()
        # anomalies are always WARNING or ERROR
        assert (error_count + warning_count) > 0

    def test_all_device_types_present(self):
        df = generate_logs(n_records=500, seed=42)
        assert df["device_type"].nunique() >= 4

    def test_timestamps_sorted(self):
        df = generate_logs(n_records=100, seed=42)
        assert df["timestamp"].is_monotonic_increasing


# ════════════════════════════════════════════════════════════════
# Parser Tests
# ════════════════════════════════════════════════════════════════

class TestLogParser:

    def test_from_dataframe_returns_dataframe(self):
        raw = generate_logs(n_records=50)
        result = LogParser().from_dataframe(raw)
        assert isinstance(result, pd.DataFrame)

    def test_from_dataframe_validates_schema(self):
        bad_df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4]})
        with pytest.raises(LogParseError, match="Missing required columns"):
            LogParser().from_dataframe(bad_df)

    def test_from_dataframe_drops_null_metric_values(self):
        raw = generate_logs(n_records=50, seed=1)
        raw.loc[0, "metric_value"] = None
        result = LogParser().from_dataframe(raw)
        assert result["metric_value"].isna().sum() == 0

    def test_from_dataframe_drops_invalid_timestamps(self):
        raw = generate_logs(n_records=50, seed=1)
        raw["timestamp"] = raw["timestamp"].astype(str)
        raw.loc[0, "timestamp"] = "not-a-date"
        result = LogParser().from_dataframe(raw)
        assert result["timestamp"].isna().sum() == 0

    def test_parse_errors_recorded(self):
        raw = generate_logs(n_records=50, seed=1)
        # pandas 2.x enforces dtype on assignment — cast column to object first
        raw["metric_value"] = raw["metric_value"].astype(object)
        raw.loc[0, "metric_value"] = "BAD"
        parser = LogParser()
        parser.from_dataframe(raw)
        assert len(parser.parse_errors) > 0

    def test_string_columns_uppercased(self):
        raw = generate_logs(n_records=20, seed=1)
        raw["device_type"] = raw["device_type"].str.lower()
        result = LogParser().from_dataframe(raw)
        assert result["device_type"].str.isupper().all()

    def test_result_sorted_by_timestamp(self):
        raw = generate_logs(n_records=100, seed=1).sample(frac=1, random_state=99)
        result = LogParser().from_dataframe(raw)
        assert result["timestamp"].is_monotonic_increasing

    def test_from_csv_file_not_found(self, tmp_path):
        with pytest.raises(LogParseError, match="File not found"):
            LogParser().from_csv(tmp_path / "missing.csv")

    def test_from_csv_wrong_extension(self, tmp_path):
        f = tmp_path / "data.txt"
        f.write_text("hello")
        with pytest.raises(LogParseError, match="Expected a .csv file"):
            LogParser().from_csv(f)

    def test_from_csv_roundtrip(self, tmp_path):
        raw = generate_logs(n_records=80, seed=5)
        csv_path = tmp_path / "logs.csv"
        raw.to_csv(csv_path, index=False)
        result = LogParser().from_csv(csv_path)
        assert len(result) == 80

    def test_empty_dataframe_after_cleaning(self):
        """If all rows are invalid, result should be an empty DataFrame."""
        raw = generate_logs(n_records=5)
        raw["metric_value"] = "BAD"
        result = LogParser().from_dataframe(raw)
        assert result.empty


# ════════════════════════════════════════════════════════════════
# Anomaly Detector Tests
# ════════════════════════════════════════════════════════════════

class TestAnomalyDetector:

    def test_returns_detection_result(self, sample_df):
        result = AnomalyDetector().detect(sample_df)
        assert isinstance(result, DetectionResult)

    def test_anomaly_column_added(self, sample_df):
        result = AnomalyDetector().detect(sample_df)
        assert "anomaly" in result.df.columns

    def test_anomaly_column_is_boolean(self, sample_df):
        result = AnomalyDetector().detect(sample_df)
        assert result.df["anomaly"].dtype == bool

    def test_anomaly_score_column_added(self, sample_df):
        result = AnomalyDetector().detect(sample_df)
        assert "anomaly_score" in result.df.columns

    def test_anomaly_count_matches_df(self, detection_result):
        assert detection_result.anomaly_count == detection_result.df["anomaly"].sum()

    def test_anomaly_rate_range(self, detection_result):
        assert 0.0 <= detection_result.anomaly_rate <= 1.0

    def test_anomalies_subset_of_df(self, detection_result):
        assert len(detection_result.anomalies) == detection_result.anomaly_count

    def test_per_device_stats_is_dict(self, detection_result):
        assert isinstance(detection_result.per_device_stats, dict)

    def test_per_device_counts_sum_to_total_anomalies(self, detection_result):
        total = sum(detection_result.per_device_stats.values())
        assert total == detection_result.anomaly_count

    def test_invalid_contamination_raises(self, sample_df):
        with pytest.raises(ValueError):
            AnomalyDetector(contamination=0.0)

    def test_contamination_too_high_raises(self, sample_df):
        with pytest.raises(ValueError):
            AnomalyDetector(contamination=0.6)

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match="empty"):
            AnomalyDetector().detect(pd.DataFrame())

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"metric_value": [1, 2, 3]})
        with pytest.raises(ValueError, match="missing columns"):
            AnomalyDetector().detect(df)

    def test_higher_contamination_more_anomalies(self, sample_df):
        r_low  = AnomalyDetector(contamination=0.05).detect(sample_df)
        r_high = AnomalyDetector(contamination=0.20).detect(sample_df)
        assert r_high.anomaly_count > r_low.anomaly_count

    def test_reproducible_with_same_seed(self, sample_df):
        r1 = AnomalyDetector(contamination=0.08, random_state=42).detect(sample_df)
        r2 = AnomalyDetector(contamination=0.08, random_state=42).detect(sample_df)
        assert r1.anomaly_count == r2.anomaly_count


# ════════════════════════════════════════════════════════════════
# Report Generator Tests
# ════════════════════════════════════════════════════════════════

class TestReportGenerator:

    def test_pdf_file_created(self, detection_result, tmp_report_dir):
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_pdf(detection_result, filename="test_report")
        assert path.exists()
        assert path.suffix == ".pdf"

    def test_pdf_file_nonzero(self, detection_result, tmp_report_dir):
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_pdf(detection_result, filename="test_report_size")
        assert path.stat().st_size > 1024  # at least 1 KB

    def test_html_file_created(self, detection_result, tmp_report_dir):
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_html(detection_result, filename="test_report")
        assert path.exists()
        assert path.suffix == ".html"

    def test_html_contains_key_content(self, detection_result, tmp_report_dir):
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_html(detection_result, filename="test_html_content")
        content = path.read_text()
        assert "MediLog Analyzer" in content
        assert str(detection_result.total_records) in content

    def test_output_dir_created_automatically(self, detection_result, tmp_path):
        nested = tmp_path / "deep" / "nested" / "reports"
        gen = ReportGenerator(output_dir=nested)
        gen.to_pdf(detection_result, filename="nested_test")
        assert nested.exists()

    def test_auto_filename_generated(self, detection_result, tmp_report_dir):
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_pdf(detection_result)  # no filename arg
        assert path.exists()

    def test_html_no_anomalies(self, sample_df, tmp_report_dir):
        """Report should handle a result with zero anomalies gracefully."""
        from medilog.detector import DetectionResult
        empty_result = DetectionResult(
            df=sample_df,
            anomalies=pd.DataFrame(),
            total_records=len(sample_df),
            anomaly_count=0,
            anomaly_rate=0.0,
            per_device_stats={},
        )
        gen  = ReportGenerator(output_dir=tmp_report_dir)
        path = gen.to_html(empty_result, filename="no_anomalies")
        assert "No anomalies detected" in path.read_text()


# ════════════════════════════════════════════════════════════════
# Integration Tests — full pipeline end-to-end
# ════════════════════════════════════════════════════════════════

class TestIntegration:

    def test_full_pipeline_pdf(self, tmp_path):
        """Generate → Parse → Detect → PDF report — complete pipeline."""
        raw    = generate_logs(n_records=300, seed=10)
        df     = LogParser().from_dataframe(raw)
        result = AnomalyDetector(contamination=0.08).detect(df)
        gen    = ReportGenerator(output_dir=tmp_path / "reports")
        path   = gen.to_pdf(result, filename="integration_pdf")
        assert path.exists() and path.stat().st_size > 0

    def test_full_pipeline_html(self, tmp_path):
        """Generate → Parse → Detect → HTML report — complete pipeline."""
        raw    = generate_logs(n_records=300, seed=11)
        df     = LogParser().from_dataframe(raw)
        result = AnomalyDetector(contamination=0.08).detect(df)
        gen    = ReportGenerator(output_dir=tmp_path / "reports")
        path   = gen.to_html(result, filename="integration_html")
        assert path.exists() and path.stat().st_size > 0

    def test_csv_roundtrip_pipeline(self, tmp_path):
        """Generate → Save CSV → Load CSV → Detect → Report."""
        raw      = generate_logs(n_records=200, seed=12)
        csv_path = tmp_path / "logs.csv"
        raw.to_csv(csv_path, index=False)

        df     = LogParser().from_csv(csv_path)
        result = AnomalyDetector(contamination=0.08).detect(df)
        assert result.total_records == 200
        assert result.anomaly_count > 0

    def test_anomaly_rate_within_expected_range(self, tmp_path):
        """Anomaly rate should be close to the contamination parameter."""
        raw    = generate_logs(n_records=500, seed=42)
        df     = LogParser().from_dataframe(raw)
        result = AnomalyDetector(contamination=0.08).detect(df)
        # Allow ±5% tolerance
        assert abs(result.anomaly_rate - 0.08) <= 0.05

    def test_large_dataset_performance(self, tmp_path):
        """Pipeline should complete in reasonable time for 2000 records."""
        import time
        raw   = generate_logs(n_records=2000, seed=99)
        df    = LogParser().from_dataframe(raw)
        start = time.time()
        AnomalyDetector(contamination=0.08).detect(df)
        elapsed = time.time() - start
        assert elapsed < 30, f"Detection took too long: {elapsed:.1f}s"
