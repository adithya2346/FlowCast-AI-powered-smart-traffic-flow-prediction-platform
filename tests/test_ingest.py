"""Phase 2 ingestion tests for FlowCast.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

# Make ``src`` importable when tests are run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ingest  # noqa: E402


class TestDatasetLoading(unittest.TestCase):
    """Loading behaviour for the three source datasets."""

    def test_load_all_returns_three_datasets(self) -> None:
        frames = ingest.load_all()
        self.assertEqual(
            set(frames),
            {"traffic_sensor_log", "weather_observations", "calendar_events"},
        )

    def test_traffic_dimensions(self) -> None:
        df = ingest.load_dataset("traffic_sensor_log")
        self.assertEqual(df.shape, (178_468, 17))

    def test_weather_dimensions(self) -> None:
        df = ingest.load_dataset("weather_observations")
        self.assertEqual(df.shape, (10_872, 7))

    def test_calendar_dimensions(self) -> None:
        df = ingest.load_dataset("calendar_events")
        self.assertEqual(df.shape, (151, 6))

    def test_required_columns_present(self) -> None:
        for name, df in ingest.load_all().items():
            spec = ingest.get_spec(name)
            missing = ingest.validate_required_columns(df, spec)
            self.assertEqual(missing, [], f"{name} is missing columns: {missing}")


class TestErrorHandling(unittest.TestCase):
    """File-not-found and invalid-name handling."""

    def test_missing_file_raises_filenotfound(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ingest.load_dataset("traffic_sensor_log", raw_dir=self._tmp_dir())

    def test_unknown_dataset_raises_keyerror(self) -> None:
        with self.assertRaises(KeyError):
            ingest.load_dataset("does_not_exist")

    def test_error_message_mentions_expected_path(self) -> None:
        tmp = self._tmp_dir()
        with self.assertRaises(FileNotFoundError) as ctx:
            ingest.load_dataset("calendar_events", raw_dir=tmp)
        self.assertIn("calendar_events.csv", str(ctx.exception))

    @staticmethod
    def _tmp_dir() -> Path:
        return PROJECT_ROOT / "tests" / "_does_not_exist"


class TestSummaries(unittest.TestCase):
    """Summary structure and content."""

    def test_summary_keys(self) -> None:
        df = ingest.load_dataset("traffic_sensor_log")
        summary = ingest.summarize_dataset(df, ingest.get_spec("traffic_sensor_log"))
        for key in (
            "rows",
            "columns",
            "column_names",
            "dtypes",
            "missing_total",
            "duplicate_rows",
            "date_min",
            "date_max",
            "dimensions_match",
        ):
            self.assertIn(key, summary)

    def test_traffic_summary_values(self) -> None:
        summary = ingest.summarize_all()["traffic_sensor_log"]
        self.assertEqual(summary["rows"], 178_468)
        self.assertEqual(summary["columns"], 17)
        self.assertTrue(summary["dimensions_match"])
        self.assertEqual(summary["date_min"], "2025-01-01")
        self.assertEqual(summary["date_max"], "2025-05-31")
        self.assertEqual(summary["duplicate_rows"], 1_767)
        self.assertEqual(summary["missing_per_column"]["congestion_level"], 26_883)

    def test_all_dimensions_match(self) -> None:
        for name, summary in ingest.summarize_all().items():
            self.assertTrue(summary["dimensions_match"], f"{name} dimensions mismatch")

    def test_format_summary_is_text(self) -> None:
        summary = ingest.summarize_all()["calendar_events"]
        text = ingest.format_summary(summary)
        self.assertIn("calendar_events", text)
        self.assertIn("151 rows x 6 cols", text)


class TestRawDataIntegrity(unittest.TestCase):
    """Loading must never modify the raw CSV files."""

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_load_does_not_modify_raw_files(self) -> None:
        for name in ingest.DATASET_SPECS:
            path = ingest.dataset_path(name)
            before = self._sha256(path)
            ingest.load_dataset(name)
            after = self._sha256(path)
            self.assertEqual(before, after, f"{name} raw file was modified during load")


if __name__ == "__main__":
    unittest.main(verbosity=2)
