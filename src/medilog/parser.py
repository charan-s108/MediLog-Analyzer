"""
parser.py
---------
Ingests and validates medical device log data from CSV files or DataFrames.
Performs schema validation, type coercion, and basic data quality checks.
"""

import pandas as pd
from pathlib import Path
from typing import Union


REQUIRED_COLUMNS = {
    "timestamp", "device_id", "device_type",
    "metric_name", "metric_value", "status",
}


class LogParseError(Exception):
    """Raised when log data fails validation."""
    pass


class LogParser:
    """
    Parses and validates medical device log files.

    Supports CSV input files and in-memory DataFrames.
    Performs column validation, type coercion and null checks.

    Example:
        >>> parser = LogParser()
        >>> df = parser.from_csv("data/logs.csv")
        >>> df = parser.from_dataframe(raw_df)
    """

    def __init__(self) -> None:
        self._parse_errors: list[str] = []

    @property
    def parse_errors(self) -> list[str]:
        """Returns list of non-fatal warnings encountered during parsing."""
        return self._parse_errors

    def from_csv(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """
        Load and validate a log CSV file.

        Args:
            filepath: Path to the CSV file.

        Returns:
            Validated and cleaned DataFrame.

        Raises:
            LogParseError: If file not found or schema is invalid.
        """
        path = Path(filepath)
        if not path.exists():
            raise LogParseError(f"File not found: {filepath}")
        if path.suffix.lower() != ".csv":
            raise LogParseError(f"Expected a .csv file, got: {path.suffix}")

        try:
            df = pd.read_csv(filepath)
        except Exception as exc:
            raise LogParseError(f"Failed to read CSV: {exc}") from exc

        return self._validate_and_clean(df)

    def from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean an in-memory DataFrame.

        Args:
            df: Raw DataFrame to validate.

        Returns:
            Validated and cleaned DataFrame.

        Raises:
            LogParseError: If required columns are missing.
        """
        return self._validate_and_clean(df.copy())

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Internal: validates schema, coerces types, drops bad rows."""
        self._parse_errors = []

        # Schema check
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise LogParseError(f"Missing required columns: {missing}")

        # Coerce types
        df["timestamp"]    = pd.to_datetime(df["timestamp"], errors="coerce")
        df["metric_value"] = pd.to_numeric(df["metric_value"], errors="coerce")

        # Drop rows with unparseable timestamps or values
        bad_ts  = df["timestamp"].isna().sum()
        bad_val = df["metric_value"].isna().sum()
        if bad_ts > 0:
            self._parse_errors.append(f"Dropped {bad_ts} rows with invalid timestamps.")
        if bad_val > 0:
            self._parse_errors.append(f"Dropped {bad_val} rows with invalid metric_value.")

        df = df.dropna(subset=["timestamp", "metric_value"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Normalize string columns
        for col in ["device_id", "device_type", "metric_name", "status"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()

        return df
