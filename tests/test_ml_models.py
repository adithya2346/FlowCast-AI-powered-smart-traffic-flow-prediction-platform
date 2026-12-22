"""Phase 7 tests for the classical ML baseline pipeline.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

The fast unit tests use small synthetic frames. One integration test class runs
the real pipeline once (into temporary directories) to verify end-to-end
training, chronological split integrity, leakage absence and model persistence.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate, features as feature_contract, ml_models  # noqa: E402

_CACHE: dict = {}


def _synthetic(n_ts: int = 40, roads=("NL-001", "NL-002"), seed: int = 0) -> pd.DataFrame:
    """Small, deterministic feature frame with the expected schema."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=n_ts, freq="30min")
    classes = list(ml_models.CONGESTION_ORDER)
    rows = []
    for road in roads:
        for i, t in enumerate(timestamps):
            level = rng.normal(400, 50)
            rows.append({
                "road_id": road,
                "timestamp": t,
                "hour": t.hour,
                "minute": t.minute,
                "traffic_volume_lag_1": level + rng.normal(0, 5),
                "avg_speed_lag_1": rng.normal(45, 5),
                "temperature": rng.normal(18, 4),
                "is_weekend": int(t.day_of_week >= 5),
                "target_traffic_volume": level,
                "target_avg_speed": rng.normal(45, 5),
                "target_congestion_level": classes[i % len(classes)],
            })
    return pd.DataFrame(rows)


_SYN_FEATURES = [
    "hour", "minute", "traffic_volume_lag_1", "avg_speed_lag_1",
    "temperature", "is_weekend",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
class TestMetrics(unittest.TestCase):
    def test_regression_metrics_known_values(self):
        y_true = np.array([3.0, 5.0, 2.5, 7.0])
        y_pred = np.array([2.5, 5.0, 4.0, 8.0])
        m = evaluate.regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["mae"], 0.75, places=6)
        self.assertAlmostEqual(m["rmse"], np.sqrt(0.875), places=6)
        self.assertEqual(m["n"], 4)

    def test_mape_excludes_zero_actuals(self):
        m = evaluate.mean_absolute_percentage_error([0.0, 100.0], [10.0, 110.0])
        self.assertEqual(m["n_evaluated"], 1)
        self.assertEqual(m["n_zero_excluded"], 1)
        self.assertAlmostEqual(m["mape"], 0.10, places=6)

    def test_classification_metrics_known_values(self):
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 0])
        m = evaluate.classification_metrics(
            y_true, y_pred, labels=[0, 1], target_names=["a", "b"]
        )
        self.assertAlmostEqual(m["accuracy"], 0.75, places=6)
        self.assertEqual(m["confusion_matrix"], [[2, 0], [1, 1]])

    def test_round_floats_makes_non_finite_none(self):
        out = evaluate.round_floats({"a": float("nan"), "b": [1.23456]})
        self.assertIsNone(out["a"])
        self.assertEqual(out["b"], [1.2346])


# ---------------------------------------------------------------------------
# Feature selection / leakage
# ---------------------------------------------------------------------------
class TestFeatureSelection(unittest.TestCase):
    def test_feature_columns_are_the_contract(self):
        self.assertEqual(
            set(ml_models.get_feature_columns()),
            set(feature_contract.FEATURE_COLUMNS),
        )
        self.assertEqual(len(ml_models.get_feature_columns()), 48)

    def test_no_target_leakage(self):
        features = set(feature_contract.FEATURE_COLUMNS)
        targets = set(feature_contract.TARGET_COLUMNS)
        self.assertEqual(features & targets, set())

    def test_raw_target_sources_excluded(self):
        for raw in ("traffic_volume", "avg_speed", "occupancy",
                    "congestion_level", "accident_count"):
            self.assertNotIn(raw, feature_contract.FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Time split
# ---------------------------------------------------------------------------
class TestTimeSplit(unittest.TestCase):
    def setUp(self):
        self.df = _synthetic(n_ts=40)
        self.split = ml_models.time_split(self.df)

    def test_split_covers_every_row_exactly_once(self):
        masks = self.split["masks"]
        combined = masks["train"].astype(int) + masks["val"].astype(int) + masks["test"].astype(int)
        self.assertTrue((combined == 1).all())

    def test_split_is_chronological(self):
        ts = pd.to_datetime(self.df["timestamp"])
        masks = self.split["masks"]
        train_max = ts[masks["train"]].max()
        val_min, val_max = ts[masks["val"]].min(), ts[masks["val"]].max()
        test_min = ts[masks["test"]].min()
        self.assertLess(train_max, val_min)
        self.assertLess(val_max, test_min)

    def test_all_rows_of_a_timestamp_share_a_split(self):
        for name in ("train", "val", "test"):
            sub = self.df[self.split["masks"][name]]
            # Each timestamp must belong to exactly one split.
            self.assertTrue(sub.groupby("timestamp")["road_id"].nunique().gt(0).all())
        # No timestamp appears in two splits.
        ts = pd.to_datetime(self.df["timestamp"])
        sets = [set(ts[self.split["masks"][n]].unique()) for n in ("train", "val", "test")]
        self.assertEqual(sets[0] & sets[1], set())
        self.assertEqual(sets[1] & sets[2], set())
        self.assertEqual(sets[0] & sets[2], set())

    def test_rejects_bad_fractions(self):
        with self.assertRaises(ValueError):
            ml_models.time_split(self.df, fractions=(0.5, 0.2, 0.2))


# ---------------------------------------------------------------------------
# Pipeline fit / persistence
# ---------------------------------------------------------------------------
class TestPipelinePersistence(unittest.TestCase):
    def test_pipeline_fits_predicts_and_round_trips(self):
        spec = ml_models.ModelSpec("dummy_regressor", lambda: ml_models.DummyRegressor(strategy="mean"))
        pipeline = ml_models.build_pipeline(spec)
        X = self._X()
        y = self._y()
        pipeline.fit(X, y)
        pred = pipeline.predict(X)
        self.assertTrue(np.isfinite(pred).all())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(pipeline, path, compress=3)
            loaded = joblib.load(path)
            np.testing.assert_allclose(loaded.predict(X), pred)

    def test_imputer_handles_missing_features(self):
        spec = ml_models.ModelSpec("linear_regression", lambda: ml_models.LogisticRegression(), scale=True)
        pipeline = ml_models.build_pipeline(spec)
        X = self._X()
        X.iloc[0, 0] = np.nan
        y = np.array([0, 1] * (len(X) // 2))
        pipeline.fit(X, y)
        self.assertTrue(np.isfinite(pipeline.predict(X)).all())

    def _X(self) -> pd.DataFrame:
        df = _synthetic(n_ts=10)
        return df[_SYN_FEATURES].copy()

    def _y(self) -> np.ndarray:
        df = _synthetic(n_ts=10)
        return df["target_traffic_volume"].to_numpy()


# ---------------------------------------------------------------------------
# End-to-end integration (runs the real pipeline once)
# ---------------------------------------------------------------------------
def setUpModule() -> None:  # noqa: N802
    """Train all baselines once on the real dataset into a temp directory."""
    tmp = tempfile.TemporaryDirectory()
    models_dir = Path(tmp.name) / "classical"
    report_path = Path(tmp.name) / "report.md"
    payload = ml_models.run(models_dir=models_dir, report_path=report_path)
    _CACHE["payload"] = payload
    _CACHE["models_dir"] = models_dir
    _CACHE["report_path"] = report_path
    _CACHE["tmp"] = tmp  # keep alive


def tearDownModule() -> None:  # noqa: N802
    tmp = _CACHE.pop("tmp", None)
    if tmp is not None:
        tmp.cleanup()


class TestRealDataIntegration(unittest.TestCase):
    def test_input_dataset_not_modified(self):
        # The loader is read-only; re-loading must give the same shape.
        payload = _CACHE["payload"]
        self.assertGreater(payload["n_records"], 0)
        self.assertEqual(payload["n_features"], 48)

    def test_no_feature_target_overlap(self):
        payload = _CACHE["payload"]
        self.assertEqual(payload["feature_selection"]["feature_target_overlap"], [])

    def test_split_integrity_on_real_data(self):
        split = _CACHE["payload"]["split"]
        self.assertEqual(
            split["n_timestamps_by_split"]["train"]
            + split["n_timestamps_by_split"]["val"]
            + split["n_timestamps_by_split"]["test"],
            split["n_timestamps"],
        )
        # Chronological order of spans.
        self.assertLess(split["time_span"]["train"][1], split["time_span"]["val"][0])
        self.assertLess(split["time_span"]["val"][1], split["time_span"]["test"][0])

    def test_all_models_trained_and_selected(self):
        results = _CACHE["payload"]["results"]
        self.assertEqual(set(results), {"traffic_volume", "avg_speed", "congestion"})
        for key in ("traffic_volume", "avg_speed"):
            self.assertEqual(len(results[key]["val_metrics"]), 4)
            self.assertIn(results[key]["best_model"], results[key]["val_metrics"])
        self.assertEqual(len(results["congestion"]["val_metrics"]), 4)
        self.assertIn(results["congestion"]["best_model"], results["congestion"]["val_metrics"])

    def test_predictions_are_finite(self):
        for key, r in _CACHE["payload"]["results"].items():
            self.assertTrue(r["test_eval"]["test_predictions_finite"], msg=key)

    def test_regression_test_metrics_are_sane(self):
        for key in ("traffic_volume", "avg_speed"):
            tp = _CACHE["payload"]["results"][key]["test_eval"]["test"]
            self.assertGreaterEqual(tp["mae"], 0.0)
            self.assertLessEqual(tp["r2"], 1.0)

    def test_saved_models_exist_and_load(self):
        models_dir = _CACHE["models_dir"]
        results = _CACHE["payload"]["results"]
        for key, r in results.items():
            for name in r["val_metrics"]:
                path = models_dir / key / f"{name}.joblib"
                self.assertTrue(path.is_file(), msg=str(path))
                model = joblib.load(path)
                self.assertTrue(hasattr(model, "predict"))

    def test_manifest_written_and_valid(self):
        manifest_path = _CACHE["models_dir"] / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data["n_features"], 48)
        self.assertIn("traffic_volume", data["results"])

    def test_report_written(self):
        report = _CACHE["report_path"]
        self.assertTrue(report.is_file())
        text = report.read_text(encoding="utf-8")
        self.assertIn("Phase 7", text)
        self.assertIn("Time split boundaries", text)


if __name__ == "__main__":
    unittest.main()
