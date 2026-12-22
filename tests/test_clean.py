"""Phase 3 cleaning tests for FlowCast.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Make ``src`` importable when tests are run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import clean, ingest  # noqa: E402

_CACHE: dict = {}


def setUpModule() -> None:  # noqa: N802 (unittest naming)
    """Clean all datasets once and record raw-file hashes before and after."""
    _CACHE["hashes_before"] = {
        name: _sha256(ingest.dataset_path(name)) for name in ingest.DATASET_SPECS
    }
    frames, stats = clean.clean_all()
    _CACHE["frames"] = frames
    _CACHE["stats"] = stats
    _CACHE["hashes_after"] = {
        name: _sha256(ingest.dataset_path(name)) for name in ingest.DATASET_SPECS
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestDuplicateHandling(unittest.TestCase):
    def test_duplicates_removed_count(self) -> None:
        self.assertEqual(_CACHE["stats"]["traffic"]["duplicate_rows_removed"], 1_767)

    def test_row_count_after_dedup(self) -> None:
        self.assertEqual(len(_CACHE["frames"]["traffic"]), 176_701)

    def test_no_duplicate_keys_remaining(self) -> None:
        df = _CACHE["frames"]["traffic"]
        self.assertEqual(df.duplicated(subset=list(clean.TRAFFIC_KEY)).sum(), 0)
        self.assertEqual(_CACHE["stats"]["traffic"]["duplicate_keys_remaining"], 0)


class TestInvalidMeasurements(unittest.TestCase):
    def test_negative_volume_marked_missing(self) -> None:
        df = _CACHE["frames"]["traffic"]
        self.assertTrue((df["traffic_volume"].dropna() >= 0).all())
        self.assertEqual(
            int(df["qc_volume_invalid"].sum()),
            _CACHE["stats"]["traffic"]["invalid_negative_volume"],
        )

    def test_speed_above_200_marked_missing(self) -> None:
        df = _CACHE["frames"]["traffic"]
        self.assertLessEqual(df["avg_speed"].max(), clean.MAX_PLAUSIBLE_SPEED_KMH)
        self.assertGreater(int(df["qc_speed_invalid"].sum()), 0)

    def test_occupancy_above_100_marked_missing(self) -> None:
        df = _CACHE["frames"]["traffic"]
        self.assertLessEqual(df["occupancy"].max(), clean.MAX_PLAUSIBLE_OCCUPANCY_PCT)
        self.assertGreater(int(df["qc_occupancy_invalid"].sum()), 0)

    def test_invalid_values_flagged_in_audit(self) -> None:
        df = _CACHE["frames"]["traffic"]
        self.assertGreater(int(df["qc_volume_invalid"].sum()), 0)
        self.assertGreater(int(df["qc_speed_invalid"].sum()), 0)
        self.assertGreater(int(df["qc_occupancy_invalid"].sum()), 0)


class TestMissingValues(unittest.TestCase):
    def test_traffic_targets_not_imputed(self) -> None:
        """Sensor metrics are flagged, not fabricated."""
        df = _CACHE["frames"]["traffic"]
        self.assertEqual(
            int(df["traffic_volume"].isna().sum()),
            _CACHE["stats"]["traffic"]["missing_volume_after"],
        )
        self.assertGreater(int(df["traffic_volume"].isna().sum()), 0)

    def test_congestion_labels_not_invented(self) -> None:
        df = _CACHE["frames"]["traffic"]
        observed = set(df["congestion_level"].dropna().unique())
        self.assertEqual(observed, {"Free-flow", "Moderate", "Heavy", "Severe"})
        self.assertEqual(
            int(df["congestion_level"].isna().sum()),
            _CACHE["stats"]["traffic"]["missing_congestion_after"],
        )

    def test_missing_indicators_preserved(self) -> None:
        df = _CACHE["frames"]["traffic"]
        for col in (
            "qc_volume_missing",
            "qc_speed_missing",
            "qc_occupancy_missing",
            "qc_congestion_missing",
        ):
            self.assertIn(col, df.columns)

    def test_weather_imputation_fills_all_gaps(self) -> None:
        df = _CACHE["frames"]["weather"]
        self.assertEqual(int(df["temperature"].isna().sum()), 0)
        self.assertEqual(int(df["visibility"].isna().sum()), 0)
        self.assertEqual(
            int(df["qc_temperature_imputed"].sum()),
            _CACHE["stats"]["weather"]["temperature_imputed"],
        )
        self.assertEqual(
            int(df["qc_visibility_imputed"].sum()),
            _CACHE["stats"]["weather"]["visibility_imputed"],
        )

    def test_calendar_structural_nulls_preserved(self) -> None:
        df = _CACHE["frames"]["calendar"]
        self.assertEqual(int(df["holiday_name"].isna().sum()), 145)
        self.assertEqual(int(df["event_name"].isna().sum()), 145)


class TestWeatherStandardization(unittest.TestCase):
    def test_only_canonical_categories(self) -> None:
        df = _CACHE["frames"]["weather"]
        self.assertTrue(
            set(df["weather_condition"].unique()).issubset(set(clean.WEATHER_CATEGORIES))
        )

    def test_overcast_mapped_to_cloudy(self) -> None:
        mapping = _CACHE["stats"]["weather"]["condition_standardised_counts"]
        # Cloudy = Cloudy(1504) + cloudy(340) + Overcast(358)
        self.assertEqual(mapping["Cloudy"], 1_504 + 340 + 358)

    def test_case_and_whitespace_normalised(self) -> None:
        mapping = _CACHE["stats"]["weather"]["condition_standardised_counts"]
        self.assertEqual(mapping["Clear"], 5_647 + 1_284 + 1_237)
        self.assertEqual(mapping["Rain"], 307 + 48 + 34 + 37)

    def test_raw_values_preserved(self) -> None:
        df = _CACHE["frames"]["weather"]
        self.assertIn("weather_condition_raw", df.columns)
        self.assertEqual(df["weather_condition_raw"].nunique(), 13)

    def test_no_unmapped_values(self) -> None:
        self.assertEqual(_CACHE["stats"]["weather"]["condition_mapping"]["unmapped_count"], 0)


class TestDateTimeStandardization(unittest.TestCase):
    @staticmethod
    def _all_iso(series: pd.Series) -> bool:
        return pd.to_datetime(series, format="%Y-%m-%d", errors="coerce").notna().all()

    def test_traffic_dates_iso(self) -> None:
        self.assertTrue(self._all_iso(_CACHE["frames"]["traffic"]["date"]))

    def test_weather_dates_iso(self) -> None:
        self.assertTrue(self._all_iso(_CACHE["frames"]["weather"]["date"]))

    def test_calendar_dates_iso(self) -> None:
        self.assertTrue(self._all_iso(_CACHE["frames"]["calendar"]["date"]))

    def test_no_date_parse_errors(self) -> None:
        for name in ("traffic", "weather", "calendar"):
            self.assertEqual(_CACHE["stats"][name]["date_parse_errors"], 0)

    def test_weather_day_first_parsed(self) -> None:
        """A day-first date is required, else 01/01 would be ambiguous."""
        weather = _CACHE["frames"]["weather"]
        self.assertEqual(weather["date"].min(), "2025-01-01")
        self.assertEqual(weather["date"].max(), "2025-05-31")

    def test_time_format_normalised(self) -> None:
        traffic = _CACHE["frames"]["traffic"]
        self.assertTrue(traffic["time"].str.match(r"^\d{2}:\d{2}$").all())


class TestVehicleDistributionParsing(unittest.TestCase):
    def test_all_values_parsed(self) -> None:
        self.assertEqual(_CACHE["stats"]["traffic"]["vehicle_dist_failed"], 0)

    def test_component_columns_created(self) -> None:
        df = _CACHE["frames"]["traffic"]
        for key in clean.VEHICLE_TYPES:
            self.assertIn(f"veh_{key}", df.columns)

    def test_components_are_fractions(self) -> None:
        df = _CACHE["frames"]["traffic"]
        totals = df[[f"veh_{k}" for k in clean.VEHICLE_TYPES]].sum(axis=1)
        self.assertTrue(np.allclose(totals.dropna(), 1.0, atol=0.05))

    def test_malformed_values_handled(self) -> None:
        series = pd.Series(
            [
                '{"2W": 0.4, "Car": 0.4, "LCV": 0.1, "HCV": 0.1}',
                "not json",
                "",
                '{"2W": 0.5}',
            ]
        )
        components, ok = clean.parse_vehicle_type_dist(series)
        self.assertTrue(bool(ok.iloc[0]))
        self.assertFalse(bool(ok.iloc[1]))
        self.assertFalse(bool(ok.iloc[2]))
        self.assertTrue(components["veh_2W"].iloc[0] == 0.4)
        self.assertTrue(pd.isna(components["veh_LCV"].iloc[1]))

    def test_no_eval_of_malicious_input(self) -> None:
        """The parser must not execute code embedded in the string."""
        series = pd.Series(['{"2W": __import__("os").getcwd()}'])
        components, ok = clean.parse_vehicle_type_dist(series)
        self.assertFalse(bool(ok.iloc[0]))
        self.assertTrue(pd.isna(components["veh_2W"].iloc[0]))


class TestRawDataPreservation(unittest.TestCase):
    def test_raw_files_unchanged_by_cleaning(self) -> None:
        self.assertEqual(_CACHE["hashes_before"], _CACHE["hashes_after"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
