"""Phase 12 tests for the multi-horizon prediction engine.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

These tests build a tiny, self-contained model bundle from a synthetic feature
frame (so no real dataset or real trained model is required) and verify:

* the derived quantities (segment lengths, speed->congestion rule),
* the documented confidence function,
* engine loading and model-load failure handling,
* structured multi-horizon predictions across all road segments,
* missing-input handling, and
* the service facade.

The real engine bundle is produced by ``python -m src.prediction_engine`` and is
not rebuilt inside the test suite.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402
from src import prediction_engine as pe  # noqa: E402
from src.prediction_service import PredictionService  # noqa: E402

ROADS = ("NL-001", "NL-002", "NL-003", "NL-004")
SEGMENT_LENGTH_KM = 2.0


def _congestion_label(speed: float) -> str:
    if speed >= 43.0:
        return "Free-flow"
    if speed >= 31.0:
        return "Moderate"
    if speed >= 19.0:
        return "Heavy"
    return "Severe"


def _synthetic(n_ts: int = 60, roads=ROADS, seed: int = 0) -> pd.DataFrame:
    """Deterministic feature frame with all contract features and every target."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=n_ts, freq="30min")
    rows = []
    for road in roads:
        for t in timestamps:
            row = {c: float(rng.normal(0.0, 1.0)) for c in feature_contract.FEATURE_COLUMNS}
            volume = float(abs(rng.normal(400.0, 60.0)))
            speed = float(np.clip(rng.normal(30.0, 12.0), 5.0, 60.0))
            row.update({
                "road_id": road,
                "timestamp": t,
                "traffic_volume": volume,
                "avg_speed": speed,
                # length_km / speed * 60 keeps the implied length constant.
                "travel_time": SEGMENT_LENGTH_KM / speed * 60.0,
                "congestion_level": _congestion_label(speed),
                "accident_count": int(rng.random() < 0.2),
                "target_traffic_volume": volume,
                "target_avg_speed": speed,
                "target_congestion_level": _congestion_label(speed),
                "target_accident_risk": int(rng.random() < 0.2),
            })
            for horizon in pe.HORIZONS:
                row[pe.horizon_target("traffic_volume", horizon)] = volume + float(rng.normal(0, 10))
                row[pe.horizon_target("avg_speed", horizon)] = speed + float(rng.normal(0, 2))
            rows.append(row)
    return pd.DataFrame(rows)


def _write_current_models(df: pd.DataFrame, split: dict, feature_cols, root: Path) -> None:
    """Write tiny stand-ins for the Phase 9 selected current-window models."""
    X = df[feature_cols]
    train = split["masks"]["train"]
    for task, target in (("traffic_volume", "target_traffic_volume"),
                         ("avg_speed", "target_avg_speed")):
        y = pd.to_numeric(df[target], errors="coerce")
        mask = train & y.notna().to_numpy()
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(n_estimators=20, max_depth=3, random_state=0)),
        ])
        pipe.fit(X[mask], y[mask].to_numpy())
        out = root / "classical" / task
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out / "selected.joblib", compress=3)

    labels = df["target_congestion_level"].map(ml_models.CONGESTION_LABEL_MAP)
    mask = train & labels.notna().to_numpy()
    clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(n_estimators=20, max_depth=3, random_state=0)),
    ])
    clf.fit(X[mask], labels[mask].astype(int).to_numpy())
    out = root / "classical" / "congestion"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out / "selected.joblib", compress=3)


class DerivedQuantityTests(unittest.TestCase):
    def test_segment_lengths_recover_constant_length(self):
        df = _synthetic()
        lengths = pe.derive_segment_lengths(df)
        self.assertEqual(set(lengths), set(ROADS))
        for value in lengths.values():
            self.assertAlmostEqual(value, SEGMENT_LENGTH_KM, places=4)

    def test_congestion_from_speed_monotonic(self):
        df = _synthetic()
        split = ml_models.time_split(df)
        centres = pe.derive_congestion_speed_centres(df, split)
        self.assertEqual(set(centres), set(ml_models.CONGESTION_ORDER))
        high, _ = pe.congestion_from_speed(70.0, centres)
        low, level = pe.congestion_from_speed(2.0, centres)
        self.assertEqual(high, "Free-flow")
        self.assertEqual(low, "Severe")
        self.assertEqual(level, ml_models.CONGESTION_LABEL_MAP["Severe"])

    def test_congestion_from_speed_requires_centres(self):
        with self.assertRaises(pe.MissingInputError):
            pe.congestion_from_speed(30.0, {})


class ConfidenceTests(unittest.TestCase):
    def test_bounds_and_monotonicity(self):
        self.assertEqual(pe.PredictionEngine.regression_confidence(100.0, 0.0), 1.0)
        self.assertEqual(pe.PredictionEngine.regression_confidence(float("nan"), 5.0), 0.0)
        loose = pe.PredictionEngine.regression_confidence(100.0, 20.0)
        tight = pe.PredictionEngine.regression_confidence(100.0, 1.0)
        self.assertTrue(0.0 <= loose < tight <= 1.0)

    def test_larger_sigma_lowers_confidence(self):
        self.assertLess(
            pe.PredictionEngine.regression_confidence(50.0, 10.0),
            pe.PredictionEngine.regression_confidence(50.0, 2.0),
        )


class EngineLoadTests(unittest.TestCase):
    def test_missing_manifest_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(pe.ModelLoadError):
                pe.PredictionEngine(models_root=tmp)

    def test_missing_model_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_dir = Path(tmp) / "prediction"
            manifest_dir.mkdir(parents=True)
            manifest = {
                "feature_columns": ["a"],
                "horizons": [30],
                "current_models": {},
                "horizon_models": {},
                "accident_risk": {"file": "accident_risk/selected.joblib"},
                "congestion": {"speed_centres": {}},
                "segment_lengths_km": {},
            }
            (manifest_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaises(pe.ModelLoadError):
                pe.PredictionEngine(models_root=tmp)


class EnginePredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="flowcast_p12_"))
        cls.df = _synthetic()
        cls.feature_cols = ml_models.get_feature_columns(cls.df)
        cls.split = ml_models.time_split(cls.df)
        _write_current_models(cls.df, cls.split, cls.feature_cols, cls._tmp)
        cls.manifest = pe.build_engine_assets(
            cls.df, models_root=cls._tmp, verbose=False,
        )
        cls.engine = pe.PredictionEngine(models_root=cls._tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _row(self, road: str = ROADS[0]):
        return self.df[self.df["road_id"] == road].iloc[-1]

    def test_manifest_assets_written(self):
        self.assertEqual(len(self.manifest["horizon_models"]), len(pe.HORIZONS) * 2)
        self.assertIn("roc_auc_test", self.manifest["accident_risk"])
        self.assertEqual(len(self.manifest["segment_lengths_km"]), len(ROADS))

    def test_engine_loads_all_models(self):
        self.assertTrue(self.engine.loaded)
        self.assertEqual(len(self.engine.horizon), len(pe.HORIZONS) * 2)
        self.assertEqual(set(self.engine.current), {"traffic_volume", "avg_speed", "congestion"})

    def test_predict_structure_and_finiteness(self):
        result = self.engine.predict(self._row(), road_id=ROADS[0])
        self.assertEqual(result["road_id"], ROADS[0])
        self.assertEqual(result["horizon_order"], list(pe.HORIZONS))
        self.assertEqual(set(result["horizons"]), {str(h) for h in pe.HORIZONS})

        current = result["current"]
        for key in ("traffic_volume", "avg_speed", "travel_time_min",
                    "accident_risk_probability", "congestion_confidence"):
            self.assertTrue(np.isfinite(current[key]), key)
        self.assertTrue(0.0 <= current["accident_risk_probability"] <= 1.0)
        self.assertIn(current["congestion_label"], ml_models.CONGESTION_ORDER)
        self.assertGreater(current["travel_time_min"], 0.0)

        for horizon, values in result["horizons"].items():
            self.assertTrue(np.isfinite(values["traffic_volume"]))
            self.assertTrue(np.isfinite(values["avg_speed"]))
            self.assertTrue(0.0 <= values["traffic_volume_confidence"] <= 1.0)
            self.assertIn(values["congestion_label"], ml_models.CONGESTION_ORDER)

    def test_predict_specific_horizon(self):
        values = self.engine.predict_horizon(self._row(), 60, road_id=ROADS[1])
        self.assertEqual(values["horizon_minutes"], 60)
        self.assertTrue(np.isfinite(values["traffic_volume"]))

    def test_unsupported_horizon_raises(self):
        with self.assertRaises(pe.MissingInputError):
            self.engine.predict_horizon(self._row(), 45, road_id=ROADS[0])

    def test_predict_all_covers_every_segment(self):
        results = self.engine.predict_all(self.df)
        self.assertEqual(set(results), set(ROADS))
        for value in results.values():
            self.assertIn("current", value)
            self.assertEqual(len(value["horizons"]), len(pe.HORIZONS))

    def test_missing_feature_raises(self):
        row = self._row().drop(index=self.feature_cols[0])
        with self.assertRaises(pe.MissingFeatureError):
            self.engine.predict(row, road_id=ROADS[0])

    def test_predict_requires_road_id(self):
        row = self._row().drop(labels=["road_id"])
        with self.assertRaises(pe.MissingInputError):
            self.engine.predict(row)

    def test_travel_time_uses_segment_length(self):
        # length 2 km at 40 km/h -> 3 minutes.
        self.assertAlmostEqual(
            self.engine.travel_time_minutes(ROADS[0], 40.0), 3.0, places=6
        )
        self.assertIsNone(self.engine.travel_time_minutes(ROADS[0], 0.0))
        self.assertIsNone(self.engine.travel_time_minutes("UNKNOWN", 40.0))


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="flowcast_p12_svc_"))
        cls.df = _synthetic()
        cls.feature_cols = ml_models.get_feature_columns(cls.df)
        split = ml_models.time_split(cls.df)
        _write_current_models(cls.df, split, cls.feature_cols, cls._tmp)
        pe.build_engine_assets(cls.df, models_root=cls._tmp, verbose=False)
        cls.engine = pe.PredictionEngine(models_root=cls._tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _service(self) -> PredictionService:
        service = PredictionService(self.engine)
        service._features = self.df  # inject the synthetic frame
        service._snapshot = None
        return service

    def test_roads_and_snapshot(self):
        service = self._service()
        self.assertEqual(service.roads(), sorted(ROADS))
        snapshot = service.latest_snapshot()
        self.assertEqual(len(snapshot), len(ROADS))

    def test_predict_includes_observed_and_selected_horizon(self):
        service = self._service()
        result = service.predict(ROADS[0], horizon=90)
        self.assertEqual(result["selected_horizon"], 90)
        self.assertIn("observed", result)
        self.assertEqual(result["observed"]["road_id"], ROADS[0])

    def test_predict_all_and_status(self):
        service = self._service()
        results = service.predict_all()
        self.assertEqual(set(results), set(ROADS))
        status = service.status()
        self.assertEqual(status["n_roads"], len(ROADS))
        self.assertEqual(status["horizons"], list(pe.HORIZONS))

    def test_unknown_segment_raises(self):
        service = self._service()
        with self.assertRaises(pe.UnknownSegmentError):
            service.predict("NL-999")

    def test_unsupported_selected_horizon_raises(self):
        service = self._service()
        with self.assertRaises(pe.MissingInputError):
            service.predict(ROADS[0], horizon=45)


if __name__ == "__main__":
    unittest.main()
