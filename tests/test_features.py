"""Phase 5 feature-engineering tests for FlowCast.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Make ``src`` importable when tests are run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import features  # noqa: E402

_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Controlled synthetic fixtures
# ---------------------------------------------------------------------------
def _synthetic_integrated(
    r1_volume=(10, 20, 30, 40, 50, 60),
    r2_volume=(1, 2, 3, 4, 5, 6),
    start: str = "2025-01-06 00:00:00",
    drop_times=(),
) -> pd.DataFrame:
    """Two roads on a clean 30-minute grid with distinct per-road volumes.

    ``2025-01-06`` is a Monday, so ``day_of_week`` is 0 for the first rows.
    ``drop_times`` removes matching ``HH:MM`` windows from *both* roads to
    exercise the grid-based gap alignment.
    """
    times = pd.date_range(start, periods=len(r1_volume), freq="30min")
    rows = []
    for road, volumes in (("R1", r1_volume), ("R2", r2_volume)):
        for ts, vol in zip(times, volumes):
            rows.append(
                {
                    "road_id": road,
                    "date": ts.strftime("%Y-%m-%d"),
                    "time": ts.strftime("%H:%M"),
                    "traffic_volume": float(vol),
                    "avg_speed": 50.0,
                    "occupancy": 20.0,
                    "congestion_level": "Free-flow",
                    "accident_count": 0,
                    "weather_condition": "Clear",
                    "temperature": 15.0,
                    "rainfall": 0.0,
                    "visibility": 10000.0,
                    "public_holiday": 0,
                    "event_flag": 0,
                    "roadwork_flag": 0,
                    "latitude": 28.6,
                    "longitude": 77.1,
                    "road_capacity": 2000,
                    "signal_timing": 40,
                }
            )
    df = pd.DataFrame(rows)
    if drop_times:
        df = df[~df["time"].isin(drop_times)].reset_index(drop=True)
    return df


def _engineer(df: pd.DataFrame):
    """Run the pipeline and return the output sorted by road then time."""
    out, stats = features.engineer_features(df)
    return out.sort_values(["road_id", "timestamp"]).reset_index(drop=True), stats


def _road(df: pd.DataFrame, road: str) -> pd.DataFrame:
    return df[df["road_id"] == road].sort_values("timestamp").reset_index(drop=True)


def _values_equal(actual: pd.Series, expected: pd.Series) -> pd.Series:
    """Elementwise equality that treats NaN == NaN as equal."""
    return (actual == expected) | (actual.isna() & expected.isna())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setUpModule() -> None:  # noqa: N802 (unittest naming)
    """Run the real pipeline once and capture the integrated-file hash."""
    integrated_path = features.PROCESSED_DIR / features.INTEGRATED_FILENAME
    _CACHE["integrated_hash_before"] = _sha256(integrated_path)

    integrated = features.load_integrated()
    engineered, stats = features.engineer_features(integrated)

    _CACHE["integrated"] = integrated
    _CACHE["features"] = engineered
    _CACHE["stats"] = stats
    _CACHE["validation"] = features.validate_features(engineered, integrated)
    _CACHE["integrated_hash_after"] = _sha256(integrated_path)


# ---------------------------------------------------------------------------
# 1. Data validation
# ---------------------------------------------------------------------------
class TestInputValidation(unittest.TestCase):
    def test_input_dimensions(self) -> None:
        self.assertEqual(_CACHE["integrated"].shape[0], 176_701)
        self.assertEqual(_CACHE["integrated"].shape[1], 45)

    def test_input_duplicate_road_timestamp_zero(self) -> None:
        self.assertEqual(_CACHE["stats"]["input"]["duplicate_road_timestamp"], 0)

    def test_road_count(self) -> None:
        self.assertEqual(_CACHE["stats"]["input"]["roads"], 25)

    def test_timestamp_is_complete(self) -> None:
        self.assertEqual(_CACHE["stats"]["input"]["unparsed_timestamps"], 0)

    def test_timestamp_matches_date_and_time(self) -> None:
        df = features.build_timestamp(_CACHE["integrated"])
        expected = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str)
        )
        self.assertTrue((df["timestamp"] == expected).all())

    def test_output_duplicate_road_timestamp_zero(self) -> None:
        self.assertEqual(_CACHE["validation"]["duplicate_road_timestamp"], 0)


# ---------------------------------------------------------------------------
# 2. Time-based features
# ---------------------------------------------------------------------------
class TestTimeFeatures(unittest.TestCase):
    def setUp(self) -> None:
        timestamps = pd.to_datetime(
            [
                "2025-01-06 00:00",  # Monday
                "2025-01-06 07:30",  # Monday, morning peak
                "2025-01-06 17:00",  # Monday, evening peak
                "2025-01-11 23:30",  # Saturday
            ]
        )
        self.out = features.add_time_features(pd.DataFrame({"timestamp": timestamps}))

    def test_hour_and_minute(self) -> None:
        self.assertEqual(list(self.out["hour"]), [0, 7, 17, 23])
        self.assertEqual(list(self.out["minute"]), [0, 30, 0, 30])

    def test_day_of_week_monday_is_zero(self) -> None:
        self.assertEqual(self.out["day_of_week"].iloc[0], 0)
        self.assertEqual(self.out["day_of_week"].iloc[3], 5)  # Saturday

    def test_day_of_month_and_month(self) -> None:
        self.assertEqual(list(self.out["day_of_month"]), [6, 6, 6, 11])
        self.assertEqual(list(self.out["month"]), [1, 1, 1, 1])

    def test_is_weekend(self) -> None:
        self.assertEqual(list(self.out["is_weekend"]), [0, 0, 0, 1])

    def test_morning_peak(self) -> None:
        self.assertEqual(list(self.out["is_morning_peak"]), [0, 1, 0, 0])

    def test_evening_peak(self) -> None:
        self.assertEqual(list(self.out["is_evening_peak"]), [0, 0, 1, 0])

    def test_is_peak_hour_is_union_of_peaks(self) -> None:
        self.assertEqual(list(self.out["is_peak_hour"]), [0, 1, 1, 0])


class TestCyclicalEncoding(unittest.TestCase):
    def setUp(self) -> None:
        timestamps = pd.to_datetime(["2025-01-06 00:00", "2025-01-06 06:00"])
        frame = features.add_time_features(pd.DataFrame({"timestamp": timestamps}))
        self.out = features.add_cyclical_features(frame)

    def test_hour_sin_cos_at_midnight(self) -> None:
        self.assertAlmostEqual(self.out["hour_sin"].iloc[0], 0.0)
        self.assertAlmostEqual(self.out["hour_cos"].iloc[0], 1.0)

    def test_hour_sin_cos_at_six(self) -> None:
        self.assertAlmostEqual(self.out["hour_sin"].iloc[1], 1.0)
        self.assertAlmostEqual(self.out["hour_cos"].iloc[1], 0.0, places=7)

    def test_day_encoding_monday(self) -> None:
        # Monday = 0 -> angle 0 -> sin 0, cos 1
        self.assertAlmostEqual(self.out["day_sin"].iloc[0], 0.0)
        self.assertAlmostEqual(self.out["day_cos"].iloc[0], 1.0)

    def test_encoding_lies_on_unit_circle_real_data(self) -> None:
        df = _CACHE["features"]
        self.assertTrue(
            np.allclose(df["hour_sin"] ** 2 + df["hour_cos"] ** 2, 1.0)
        )
        self.assertTrue(np.allclose(df["day_sin"] ** 2 + df["day_cos"] ** 2, 1.0))


# ---------------------------------------------------------------------------
# 3. Lag features (road-specific)
# ---------------------------------------------------------------------------
class TestLagFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.out, _ = _engineer(_synthetic_integrated())
        self.r1 = _road(self.out, "R1")

    def test_lag_1_uses_previous_value_within_road(self) -> None:
        # R1 volumes: 10, 20, 30, 40, 50, 60
        self.assertTrue(pd.isna(self.r1["traffic_volume_lag_1"].iloc[0]))
        self.assertEqual(
            list(self.r1["traffic_volume_lag_1"].iloc[1:]), [10, 20, 30, 40, 50]
        )

    def test_lag_2_and_lag_3(self) -> None:
        self.assertEqual(self.r1["traffic_volume_lag_2"].iloc[2], 10)
        self.assertEqual(self.r1["traffic_volume_lag_3"].iloc[3], 10)

    def test_lag_4(self) -> None:
        self.assertTrue(self.r1["traffic_volume_lag_4"].iloc[:4].isna().all())
        self.assertEqual(self.r1["traffic_volume_lag_4"].iloc[4], 10)
        self.assertEqual(self.r1["traffic_volume_lag_4"].iloc[5], 20)

    def test_speed_and_occupancy_lags_exist(self) -> None:
        for col in (
            "avg_speed_lag_1",
            "avg_speed_lag_4",
            "occupancy_lag_1",
            "occupancy_lag_4",
        ):
            self.assertIn(col, self.out.columns)

    def test_gap_is_not_skipped(self) -> None:
        """A missing window yields NaN lag, not the value before the gap."""
        out, _ = _engineer(_synthetic_integrated(drop_times=("00:30",)))
        r1 = _road(out, "R1").set_index("time")
        # times present: 00:00, 01:00, 01:30, 02:00, 02:30
        self.assertTrue(pd.isna(r1.loc["01:00", "traffic_volume_lag_1"]))
        self.assertEqual(
            r1.loc["01:30", "traffic_volume_lag_1"],
            r1.loc["01:00", "traffic_volume"],
        )

    def test_real_data_lag_equals_previous_observed_row(self) -> None:
        df = _CACHE["features"].sort_values(["road_id", "timestamp"])
        for road, group in df.groupby("road_id"):
            group = group.sort_values("timestamp")
            consecutive = group["timestamp"].diff() == pd.Timedelta("30min")
            expected = group["traffic_volume"].shift(1)
            actual = group["traffic_volume_lag_1"]
            self.assertTrue(
                _values_equal(actual, expected)[consecutive].all(), msg=road
            )
            self.assertTrue(actual[~consecutive].isna().all(), msg=road)


# ---------------------------------------------------------------------------
# 4. Cross-road leakage
# ---------------------------------------------------------------------------
class TestNoCrossRoadLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.out, _ = _engineer(
            _synthetic_integrated(r1_volume=(10, 20, 30, 40, 50, 60))
        )
        self.r1 = _road(self.out, "R1")
        self.r2 = _road(self.out, "R2")

    def test_second_road_first_lag_is_nan(self) -> None:
        self.assertTrue(pd.isna(self.r2["traffic_volume_lag_1"].iloc[0]))

    def test_first_road_last_value_does_not_leak_into_second(self) -> None:
        self.assertEqual(self.r1["traffic_volume"].iloc[-1], 60)
        self.assertNotEqual(self.r2["traffic_volume_lag_1"].iloc[0], 60)

    def test_each_road_lags_its_own_series(self) -> None:
        # R2 lags follow R2's values 1,2,3,4,5,6 - never R1's.
        self.assertEqual(list(self.r2["traffic_volume_lag_1"].iloc[1:]), [1, 2, 3, 4, 5])

    def test_real_data_first_row_per_road_is_nan(self) -> None:
        df = _CACHE["features"].sort_values(["road_id", "timestamp"])
        for road, group in df.groupby("road_id"):
            first = group.sort_values("timestamp").iloc[0]
            self.assertTrue(pd.isna(first["traffic_volume_lag_1"]), msg=road)


# ---------------------------------------------------------------------------
# 5. Rolling features
# ---------------------------------------------------------------------------
class TestRollingFeatures(unittest.TestCase):
    def test_rolling_mean_3_uses_shifted_window(self) -> None:
        out, _ = _engineer(_synthetic_integrated())
        r1 = _road(out, "R1")
        # shift(1) then window 3 -> needs 3 prior values, excludes current.
        self.assertTrue(r1["traffic_volume_rolling_mean_3"].iloc[:3].isna().all())
        self.assertAlmostEqual(r1["traffic_volume_rolling_mean_3"].iloc[3], 20.0)
        self.assertAlmostEqual(r1["traffic_volume_rolling_mean_3"].iloc[4], 30.0)
        self.assertAlmostEqual(r1["traffic_volume_rolling_mean_3"].iloc[5], 40.0)

    def test_rolling_mean_6(self) -> None:
        vols = list(range(0, 9))
        out, _ = _engineer(_synthetic_integrated(r1_volume=vols, r2_volume=vols))
        r1 = _road(out, "R1")
        self.assertTrue(r1["traffic_volume_rolling_mean_6"].iloc[:6].isna().all())
        self.assertAlmostEqual(
            r1["traffic_volume_rolling_mean_6"].iloc[6], float(np.mean(vols[0:6]))
        )

    def test_rolling_mean_12(self) -> None:
        vols = list(range(0, 14))
        out, _ = _engineer(_synthetic_integrated(r1_volume=vols, r2_volume=vols))
        r1 = _road(out, "R1")
        self.assertTrue(r1["traffic_volume_rolling_mean_12"].iloc[:12].isna().all())
        self.assertAlmostEqual(
            r1["traffic_volume_rolling_mean_12"].iloc[12], float(np.mean(vols[0:12]))
        )
        self.assertAlmostEqual(
            r1["traffic_volume_rolling_mean_12"].iloc[13], float(np.mean(vols[1:13]))
        )

    def test_speed_and_occupancy_rolling(self) -> None:
        out, _ = _engineer(_synthetic_integrated())
        r1 = _road(out, "R1")
        # constant speed/occupancy -> rolling equals the constant where defined.
        self.assertAlmostEqual(r1["avg_speed_rolling_mean_3"].iloc[3], 50.0)
        self.assertAlmostEqual(r1["occupancy_rolling_mean_3"].iloc[3], 20.0)


class TestNoCurrentTargetLeakage(unittest.TestCase):
    def setUp(self) -> None:
        # An outlier current value tests that the current window is excluded.
        self.out, _ = _engineer(
            _synthetic_integrated(
                r1_volume=(10, 10, 10, 1000, 10, 10),
                r2_volume=(10, 10, 10, 10, 10, 10),
            )
        )
        self.r1 = _road(self.out, "R1")

    def test_rolling_excludes_current_outlier(self) -> None:
        # mean of the 3 preceding values (10,10,10) - never the 1000 at index 3.
        self.assertAlmostEqual(self.r1["traffic_volume_rolling_mean_3"].iloc[3], 10.0)

    def test_lag_excludes_current_value(self) -> None:
        self.assertAlmostEqual(self.r1["traffic_volume_lag_1"].iloc[3], 10.0)
        self.assertNotAlmostEqual(
            self.r1["traffic_volume_lag_1"].iloc[3],
            self.r1["traffic_volume"].iloc[3],
        )


# ---------------------------------------------------------------------------
# 6. Future prediction targets
# ---------------------------------------------------------------------------
class TestFutureTargets(unittest.TestCase):
    def setUp(self) -> None:
        self.out, _ = _engineer(_synthetic_integrated())
        self.r1 = _road(self.out, "R1")
        self.r2 = _road(self.out, "R2")

    def test_30min_target_is_next_value(self) -> None:
        self.assertEqual(
            list(self.r1["target_traffic_volume_30min"].iloc[:5]), [20, 30, 40, 50, 60]
        )
        self.assertTrue(pd.isna(self.r1["target_traffic_volume_30min"].iloc[5]))

    def test_60_90_120min_offsets(self) -> None:
        # R1 volumes 10,20,30,40,50,60
        self.assertEqual(self.r1["target_traffic_volume_60min"].iloc[0], 30)
        self.assertEqual(self.r1["target_traffic_volume_90min"].iloc[0], 40)
        self.assertEqual(self.r1["target_traffic_volume_120min"].iloc[0], 50)
        self.assertTrue(self.r1["target_traffic_volume_120min"].iloc[2:].isna().all())

    def test_speed_future_targets_exist(self) -> None:
        for horizon in features.FUTURE_HORIZONS:
            self.assertIn(f"target_avg_speed_{horizon}min", self.out.columns)

    def test_future_target_does_not_cross_road_boundary(self) -> None:
        # R1's last row must be NaN, never R2's first value.
        self.assertTrue(pd.isna(self.r1["target_traffic_volume_30min"].iloc[-1]))
        self.assertNotEqual(self.r1["target_traffic_volume_30min"].iloc[-1], 1)
        self.assertTrue(pd.isna(self.r2["target_traffic_volume_30min"].iloc[-1]))

    def test_real_data_future_alignment(self) -> None:
        df = _CACHE["features"].sort_values(["road_id", "timestamp"])
        for road, group in df.groupby("road_id"):
            group = group.sort_values("timestamp")
            nxt = group["timestamp"].shift(-1)
            aligned = (nxt - group["timestamp"]) == pd.Timedelta("30min")
            expected = group["traffic_volume"].shift(-1)
            actual = group["target_traffic_volume_30min"]
            self.assertTrue(
                _values_equal(actual, expected)[aligned].all(), msg=road
            )
            self.assertTrue(actual[~aligned].isna().all(), msg=road)


# ---------------------------------------------------------------------------
# 7. Weather and calendar features
# ---------------------------------------------------------------------------
class TestWeatherFeatures(unittest.TestCase):
    def test_one_hot_and_indicators(self) -> None:
        df = pd.DataFrame(
            {
                "weather_condition": ["Clear", "Cloudy", "Rain", "Fog"],
                "visibility": [10000.0, 6000.0, 1500.0, 400.0],
            }
        )
        out = features.add_weather_features(df)
        self.assertEqual(list(out["weather_clear"]), [1, 0, 0, 0])
        self.assertEqual(list(out["weather_rain"]), [0, 0, 1, 0])
        self.assertEqual(list(out["is_rainy"]), [0, 0, 1, 0])
        self.assertEqual(list(out["is_foggy"]), [0, 0, 0, 1])
        # threshold 2000 m
        self.assertEqual(list(out["is_low_visibility"]), [0, 0, 1, 1])

    def test_one_hot_sums_to_total_real_data(self) -> None:
        df = _CACHE["features"]
        one_hot = df[["weather_clear", "weather_cloudy", "weather_rain", "weather_fog"]]
        self.assertTrue((one_hot.sum(axis=1) == 1).all())


class TestCalendarFeatures(unittest.TestCase):
    def test_special_day_is_union_of_flags(self) -> None:
        df = pd.DataFrame(
            {
                "public_holiday": [0, 1, 0, 0],
                "event_flag": [0, 0, 1, 0],
                "roadwork_flag": [0, 0, 0, 1],
            }
        )
        out = features.add_calendar_features(df)
        self.assertEqual(list(out["is_special_day"]), [0, 1, 1, 1])

    def test_real_data_special_day_matches_flags(self) -> None:
        df = _CACHE["features"]
        expected = (
            (df["public_holiday"] == 1)
            | (df["event_flag"] == 1)
            | (df["roadwork_flag"] == 1)
        ).astype(int)
        self.assertTrue((df["is_special_day"] == expected).all())

    def test_event_names_are_not_numeric_features(self) -> None:
        # Structural nulls must never be treated as missing numeric features.
        self.assertNotIn("holiday_name", features.FEATURE_COLUMNS)
        self.assertNotIn("event_name", features.FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 8. Target definitions
# ---------------------------------------------------------------------------
class TestAccidentRiskTarget(unittest.TestCase):
    def test_binary_definition_from_accident_count(self) -> None:
        df = _synthetic_integrated()
        df["accident_count"] = [0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        out, stats = _engineer(df)
        risk = out["target_accident_risk"]
        self.assertTrue(set(risk.unique()).issubset({0, 1}))
        self.assertEqual(int((risk == 1).sum()), 2)
        self.assertEqual(stats["targets"]["accident_risk_definition"],
                         "1 if accident_count > 0 else 0")

    def test_real_data_accident_risk(self) -> None:
        df = _CACHE["features"]
        counts = df["accident_count"]
        self.assertTrue((df["target_accident_risk"] == (counts > 0).astype(int)).all())
        self.assertEqual(int((df["target_accident_risk"] == 1).sum()), 1_652)

    def test_target_congestion_is_categorical(self) -> None:
        df = _CACHE["features"]
        observed = set(df["target_congestion_level"].dropna().unique())
        self.assertEqual(observed, {"Free-flow", "Moderate", "Heavy", "Severe"})


# ---------------------------------------------------------------------------
# 9. Dataset integrity / leakage contract
# ---------------------------------------------------------------------------
class TestDatasetIntegrity(unittest.TestCase):
    def test_rows_preserved(self) -> None:
        self.assertEqual(len(_CACHE["features"]), len(_CACHE["integrated"]))

    def test_no_duplicate_output_keys(self) -> None:
        df = _CACHE["features"]
        self.assertEqual(int(df.duplicated(subset=["road_id", "timestamp"]).sum()), 0)

    def test_all_feature_columns_present(self) -> None:
        missing = [c for c in features.FEATURE_COLUMNS if c not in _CACHE["features"].columns]
        self.assertEqual(missing, [])

    def test_all_target_columns_present(self) -> None:
        missing = [c for c in features.TARGET_COLUMNS if c not in _CACHE["features"].columns]
        self.assertEqual(missing, [])

    def test_features_and_targets_are_disjoint(self) -> None:
        overlap = sorted(set(features.FEATURE_COLUMNS) & set(features.TARGET_COLUMNS))
        self.assertEqual(overlap, [])

    def test_raw_target_sources_not_in_features(self) -> None:
        for col in ("traffic_volume", "avg_speed", "occupancy",
                    "congestion_level", "accident_count"):
            self.assertNotIn(col, features.FEATURE_COLUMNS)

    def test_flag_columns_keep_integer_dtype(self) -> None:
        df = _CACHE["features"]
        for col in (
            "hour", "minute", "day_of_week", "day_of_month", "month",
            "is_weekend", "is_morning_peak", "is_evening_peak", "is_peak_hour",
            "weather_clear", "weather_cloudy", "weather_rain", "weather_fog",
            "is_rainy", "is_foggy", "is_low_visibility",
            "public_holiday", "event_flag", "roadwork_flag", "is_special_day",
            "target_accident_risk",
        ):
            self.assertTrue(pd.api.types.is_integer_dtype(df[col]), msg=col)


class TestInputPreservation(unittest.TestCase):
    def test_integrated_file_unchanged(self) -> None:
        self.assertEqual(
            _CACHE["integrated_hash_before"], _CACHE["integrated_hash_after"]
        )


class TestSaveFeatures(unittest.TestCase):
    def test_save_features_writes_file(self) -> None:
        mini = _CACHE["features"].head(50)
        with tempfile.TemporaryDirectory() as tmp:
            path = features.save_features(mini, processed_dir=tmp, filename="mini.csv")
            self.assertTrue(Path(path).is_file())
            back = pd.read_csv(path, low_memory=False)
            self.assertEqual(back.shape, mini.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
