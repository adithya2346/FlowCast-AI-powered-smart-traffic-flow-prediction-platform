"""Phase 4 integration tests for FlowCast.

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

from src import ingest, integrate  # noqa: E402

_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Controlled synthetic fixtures
# ---------------------------------------------------------------------------
def _synthetic_traffic() -> pd.DataFrame:
    """Two 30-minute windows inside each of two consecutive hours."""
    return pd.DataFrame(
        {
            "road_id": ["R1", "R1", "R1", "R1"],
            "road_name": ["Main St"] * 4,
            "weather_station_id": ["WS-A"] * 4,
            "date": ["2025-01-01"] * 4,
            "time": ["07:00", "07:30", "08:00", "08:30"],
            "traffic_volume": [100, 110, 120, 130],
            "avg_speed": [50.0, 48.0, 46.0, 44.0],
        }
    )


def _synthetic_weather() -> pd.DataFrame:
    """Hourly observations - one per hour."""
    return pd.DataFrame(
        {
            "station_id": ["WS-A", "WS-A"],
            "date": ["2025-01-01", "2025-01-01"],
            "time": ["07:00", "08:00"],
            "weather_condition": ["Rain", "Clear"],
            "temperature": [10.0, 12.0],
            "rainfall": [1.5, 0.0],
            "visibility": [4.0, 9.0],
        }
    )


def _synthetic_calendar() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2025-01-01"],
            "public_holiday": [1],
            "holiday_name": ["New Year"],
            "event_flag": [0],
            "event_name": [None],
            "roadwork_flag": [0],
        }
    )


def setUpModule() -> None:  # noqa: N802 (unittest naming)
    """Run the real integration once and capture input hashes before/after."""
    raw_paths = {name: ingest.dataset_path(name) for name in ingest.DATASET_SPECS}
    interim_paths = {
        name: integrate.INTERIM_DIR / filename
        for name, filename in integrate.CLEANED_FILES.items()
    }
    _CACHE["raw_before"] = {n: _sha256(p) for n, p in raw_paths.items()}
    _CACHE["interim_before"] = {n: _sha256(p) for n, p in interim_paths.items()}

    integrated, stats = integrate.integrate_all()
    _CACHE["integrated"] = integrated
    _CACHE["stats"] = stats

    _CACHE["raw_after"] = {n: _sha256(p) for n, p in raw_paths.items()}
    _CACHE["interim_after"] = {n: _sha256(p) for n, p in interim_paths.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Controlled-data tests
# ---------------------------------------------------------------------------
class TestWeatherTimeAlignment(unittest.TestCase):
    def setUp(self) -> None:
        merged, _ = integrate.integrate_traffic_weather(
            _synthetic_traffic(), _synthetic_weather()
        )
        self.merged = merged.set_index("time")

    def test_hour_floored_from_half_past(self) -> None:
        self.assertEqual(self.merged.loc["07:30", integrate.WEATHER_HOUR_COL], "07:00")
        self.assertEqual(self.merged.loc["08:30", integrate.WEATHER_HOUR_COL], "08:00")

    def test_on_the_hour_unchanged(self) -> None:
        self.assertEqual(self.merged.loc["07:00", integrate.WEATHER_HOUR_COL], "07:00")

    def test_first_weather_hour_broadcast_to_both_windows(self) -> None:
        self.assertEqual(self.merged.loc["07:00", "temperature"], 10.0)
        self.assertEqual(self.merged.loc["07:30", "temperature"], 10.0)
        self.assertEqual(self.merged.loc["07:00", "weather_condition"], "Rain")
        self.assertEqual(self.merged.loc["07:30", "weather_condition"], "Rain")

    def test_second_weather_hour_broadcast_to_both_windows(self) -> None:
        self.assertEqual(self.merged.loc["08:00", "temperature"], 12.0)
        self.assertEqual(self.merged.loc["08:30", "temperature"], 12.0)
        self.assertEqual(self.merged.loc["08:00", "weather_condition"], "Clear")
        self.assertEqual(self.merged.loc["08:30", "weather_condition"], "Clear")

    def test_one_observation_per_hour_not_per_window(self) -> None:
        """The two windows in an hour share a single weather observation."""
        hour07 = self.merged.loc[["07:00", "07:30"], "temperature"].unique()
        self.assertEqual(list(hour07), [10.0])


class TestCalendarMatching(unittest.TestCase):
    def test_matched_date_applies_flags(self) -> None:
        traffic = integrate.add_weather_hour(_synthetic_traffic())
        result, stats = integrate.integrate_calendar(traffic, _synthetic_calendar())
        self.assertTrue((result["public_holiday"] == 1).all())
        self.assertTrue((result["holiday_name"] == "New Year").all())
        self.assertTrue((result["qc_calendar_matched"] == 1).all())
        self.assertEqual(stats["matched_rows"], 4)

    def test_absent_date_defaults_flags_only(self) -> None:
        """A date with no calendar row means 'no event' -> flags default to 0."""
        traffic = _synthetic_traffic()
        traffic.loc[:, "date"] = "2025-01-02"  # not present in calendar
        result, stats = integrate.integrate_calendar(traffic, _synthetic_calendar())
        self.assertEqual(len(result), 4)  # rows preserved
        for col in ("public_holiday", "event_flag", "roadwork_flag"):
            self.assertTrue((result[col] == 0).all())
        self.assertTrue(result["holiday_name"].isna().all())
        self.assertTrue(result["event_name"].isna().all())
        self.assertTrue((result["qc_calendar_matched"] == 0).all())
        self.assertEqual(stats["unmatched_rows"], 4)


class TestRowPreservationAndMultiplication(unittest.TestCase):
    def test_traffic_rows_preserved_on_synthetic(self) -> None:
        traffic, weather, calendar = (
            _synthetic_traffic(),
            _synthetic_weather(),
            _synthetic_calendar(),
        )
        tw, _ = integrate.integrate_traffic_weather(traffic, weather)
        result, _ = integrate.integrate_calendar(tw, calendar)
        self.assertEqual(len(result), len(traffic))

    def test_no_row_multiplication_on_synthetic(self) -> None:
        traffic, weather, calendar = (
            _synthetic_traffic(),
            _synthetic_weather(),
            _synthetic_calendar(),
        )
        tw, _ = integrate.integrate_traffic_weather(traffic, weather)
        result, _ = integrate.integrate_calendar(tw, calendar)
        self.assertEqual(len(result) - len(traffic), 0)

    def test_output_dimensions_on_controlled_data(self) -> None:
        traffic, weather, calendar = (
            _synthetic_traffic(),
            _synthetic_weather(),
            _synthetic_calendar(),
        )
        tw, _ = integrate.integrate_traffic_weather(traffic, weather)
        result, _ = integrate.integrate_calendar(tw, calendar)
        self.assertEqual(result.shape[0], 4)
        for col in (
            "road_id",
            "date",
            "time",
            integrate.WEATHER_HOUR_COL,
            "weather_condition",
            "temperature",
            "public_holiday",
            "event_flag",
            "roadwork_flag",
            "qc_weather_matched",
            "qc_calendar_matched",
        ):
            self.assertIn(col, result.columns)


class TestDuplicateJoinPrevention(unittest.TestCase):
    def test_duplicate_weather_key_rejected(self) -> None:
        weather = pd.concat(
            [_synthetic_weather(), _synthetic_weather().iloc[[0]]], ignore_index=True
        )
        with self.assertRaises(ValueError):
            integrate.integrate_traffic_weather(_synthetic_traffic(), weather)

    def test_duplicate_calendar_date_rejected(self) -> None:
        calendar = pd.concat(
            [_synthetic_calendar(), _synthetic_calendar()], ignore_index=True
        )
        with self.assertRaises(ValueError):
            integrate.integrate_calendar(_synthetic_traffic(), calendar)

    def test_assert_unique_keys_message(self) -> None:
        dup = pd.DataFrame({"date": ["2025-01-01", "2025-01-01"]})
        with self.assertRaises(ValueError) as ctx:
            integrate.assert_unique_keys(dup, ("date",), "Calendar events")
        self.assertIn("not unique", str(ctx.exception))


class TestMissingWeatherHandling(unittest.TestCase):
    def test_window_without_weather_is_kept_and_flagged(self) -> None:
        traffic = _synthetic_traffic()
        # Drop the 08:00 weather hour, leaving 08:00 and 08:30 unmatched.
        weather = _synthetic_weather().iloc[[0]]
        result, stats = integrate.integrate_traffic_weather(traffic, weather)
        self.assertEqual(len(result), len(traffic))  # no rows dropped
        unmatched = result[result["time"].isin(["08:00", "08:30"])]
        self.assertTrue((unmatched["qc_weather_matched"] == 0).all())
        self.assertTrue(unmatched["temperature"].isna().all())
        self.assertEqual(stats["unmatched_rows"], 2)

    def test_matched_flag_marks_matched_rows(self) -> None:
        result, _ = integrate.integrate_traffic_weather(
            _synthetic_traffic(), _synthetic_weather()
        )
        self.assertTrue((result["qc_weather_matched"] == 1).all())


class TestJoinKeyStandardization(unittest.TestCase):
    def test_day_first_date_normalised(self) -> None:
        weather = pd.DataFrame(
            {"station_id": [" WS-A "], "date": ["01/02/2025"], "time": ["7:00"]}
        )
        keys = integrate.standardize_join_keys(
            _synthetic_traffic(), weather, _synthetic_calendar()
        )
        self.assertEqual(keys["weather"]["date"].iloc[0], "2025-02-01")
        self.assertEqual(keys["weather"]["station_id"].iloc[0], "WS-A")

    def test_input_frames_not_mutated(self) -> None:
        weather = pd.DataFrame(
            {"station_id": ["WS-A"], "date": ["01/02/2025"], "time": ["07:00"]}
        )
        before = weather.copy(deep=True)
        integrate.standardize_join_keys(_synthetic_traffic(), weather, _synthetic_calendar())
        pd.testing.assert_frame_equal(weather, before)


# ---------------------------------------------------------------------------
# Real-data integration tests
# ---------------------------------------------------------------------------
class TestRealDataIntegration(unittest.TestCase):
    def test_input_row_counts(self) -> None:
        self.assertEqual(_CACHE["stats"]["input_rows"]["traffic"], 176_701)
        self.assertEqual(_CACHE["stats"]["input_rows"]["weather"], 10_872)
        self.assertEqual(_CACHE["stats"]["input_rows"]["calendar"], 151)

    def test_output_dimensions(self) -> None:
        self.assertEqual(_CACHE["stats"]["output_rows"], 176_701)
        self.assertEqual(len(_CACHE["integrated"].columns), 45)

    def test_traffic_rows_preserved(self) -> None:
        self.assertTrue(_CACHE["stats"]["validation"]["traffic_rows_preserved"])
        self.assertEqual(len(_CACHE["integrated"]), 176_701)

    def test_no_row_multiplication(self) -> None:
        self.assertEqual(_CACHE["stats"]["validation"]["row_multiplication"], 0)

    def test_all_weather_matched(self) -> None:
        self.assertEqual(_CACHE["stats"]["validation"]["weather_unmatched_rows"], 0)
        self.assertEqual(_CACHE["stats"]["validation"]["weather_matched_rows"], 176_701)

    def test_all_calendar_matched(self) -> None:
        self.assertEqual(_CACHE["stats"]["validation"]["calendar_unmatched_rows"], 0)
        self.assertEqual(_CACHE["stats"]["validation"]["calendar_matched_rows"], 176_701)

    def test_no_duplicate_output_keys(self) -> None:
        self.assertEqual(
            _CACHE["stats"]["validation"]["duplicate_output_traffic_keys"], 0
        )

    def test_no_new_missing_values_introduced_by_joins(self) -> None:
        """Joins add no missingness: weather columns are fully populated."""
        df = _CACHE["integrated"]
        for col in ("weather_condition", "temperature", "rainfall", "visibility"):
            self.assertEqual(int(df[col].isna().sum()), 0)

    def test_required_output_columns_present(self) -> None:
        self.assertEqual(_CACHE["stats"]["missing_required_columns"], [])

    def test_hourly_alignment_across_real_data(self) -> None:
        """Every traffic row's weather_hour is the floor of its time."""
        df = _CACHE["integrated"]
        expected = df["time"].str.slice(0, 2) + ":00"
        self.assertTrue((df[integrate.WEATHER_HOUR_COL] == expected).all())


class TestInputDataPreservation(unittest.TestCase):
    def test_raw_files_unchanged(self) -> None:
        self.assertEqual(_CACHE["raw_before"], _CACHE["raw_after"])

    def test_interim_files_unchanged(self) -> None:
        self.assertEqual(_CACHE["interim_before"], _CACHE["interim_after"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
