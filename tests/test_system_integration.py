"""FlowCast - Phase 18 system integration & end-to-end tests.

Complements the phase-level unit tests with whole-system checks required by
Phase 18 that the per-module tests do not cover:

* data validation - dataset integrity, feature/target separation (no target
  leakage) and chronological split integrity,
* model + prediction-engine integration - real models load and produce valid,
  finite multi-horizon forecasts for every road segment,
* dashboard integration - every required dashboard view renders without error
  (rendered headlessly with ``streamlit.testing.v1.AppTest``),
* performance - model-load and prediction latency are measured and bounded.

The data/model-backed tests are skipped cleanly when the Phase 5 dataset or the
Phase 12 model bundle is not present, so a fresh checkout still passes.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402
from src.prediction_service import PredictionService  # noqa: E402

FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "flowcast_features.csv"
PREDICTION_MANIFEST = PROJECT_ROOT / "models" / "final" / "prediction" / "manifest.json"
APP_PATH = PROJECT_ROOT / "dashboard" / "app.py"

_HAS_DATA = FEATURES_CSV.is_file()
_HAS_MODELS = _HAS_DATA and PREDICTION_MANIFEST.is_file()

# Titles of the nine required dashboard views, resolved from the NAV registry.
_EXPECTED_HORIZONS = (30, 60, 90, 120)
_CONGESTION_ORDER = ("Free-flow", "Moderate", "Heavy", "Severe")


def _required_view_titles():
    from dashboard.views import NAV, REQUIRED_VIEWS
    by_key = {opt["key"]: opt["title"] for opt in NAV}
    return [by_key[k] for k in REQUIRED_VIEWS if k in by_key]


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------
@unittest.skipUnless(_HAS_DATA, "engineered dataset not present")
class TestDataValidation(unittest.TestCase):
    """Dataset integrity, leakage and chronological-split validation."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(FEATURES_CSV, low_memory=False)

    def test_dataset_integrity(self):
        self.assertGreater(len(self.df), 0)
        self.assertIn("road_id", self.df.columns)
        self.assertIn("timestamp", self.df.columns)
        self.assertGreater(self.df["road_id"].nunique(), 1)
        self.assertEqual(self.df["timestamp"].notna().all(), True)

    def test_no_target_leakage_in_features(self):
        targets = set(feature_contract.TARGET_COLUMNS)
        leakage = [c for c in feature_contract.FEATURE_COLUMNS if c in targets]
        self.assertEqual(leakage, [], "engineered features must not include any target column")
        # The persisted model feature list must be leak-free too.
        got = ml_models.get_feature_columns(self.df)
        self.assertEqual(set(got) & targets, set())

    def test_chronological_split_integrity(self):
        split = ml_models.time_split(self.df)
        ts = pd.to_datetime(self.df["timestamp"], errors="coerce")
        train_max = ts[split["masks"]["train"]].max()
        val_min = ts[split["masks"]["val"]].min()
        val_max = ts[split["masks"]["val"]].max()
        test_min = ts[split["masks"]["test"]].min()
        self.assertLess(train_max, val_min, "train must end before validation starts")
        self.assertLess(val_max, test_min, "validation must end before test starts")
        # chronological masks are disjoint and cover every row
        total = sum(int(split["masks"][k].sum()) for k in ("train", "val", "test"))
        self.assertEqual(total, len(self.df))


# ---------------------------------------------------------------------------
# Model + prediction-engine integration
# ---------------------------------------------------------------------------
@unittest.skipUnless(_HAS_MODELS, "prediction model bundle not present")
class TestPredictionIntegration(unittest.TestCase):
    """The real models load and produce valid forecasts for every segment."""

    @classmethod
    def setUpClass(cls):
        cls.service = PredictionService()
        cls.roads = cls.service.roads()

    def test_models_load_and_horizons(self):
        status = self.service.status()
        self.assertEqual(tuple(status["horizons"]), _EXPECTED_HORIZONS)
        self.assertGreaterEqual(len(status.get("current_models") or []), 3)
        self.assertTrue(status.get("accident_risk_model"))

    def test_single_prediction_is_valid(self):
        result = self.service.predict(self.roads[0], horizon=60)
        self.assertIn("current", result)
        self.assertEqual(result["horizon_order"], list(_EXPECTED_HORIZONS))
        current = result["current"]
        self.assertTrue(np.isfinite(current["traffic_volume"]))
        self.assertTrue(np.isfinite(current["avg_speed"]))
        self.assertIn(current["congestion_label"], _CONGESTION_ORDER)
        for h in _EXPECTED_HORIZONS:
            forecast = result["horizons"][str(h)]
            self.assertTrue(np.isfinite(forecast["traffic_volume"]))
            self.assertTrue(np.isfinite(forecast["avg_speed"]))
            self.assertIn(forecast["congestion_label"], _CONGESTION_ORDER)

    def test_all_segments_produce_finite_forecasts(self):
        forecasts = self.service.predict_all()
        self.assertEqual(len(forecasts), len(self.roads))
        for road_id, result in forecasts.items():
            self.assertEqual(result["road_id"], road_id)
            values = [result["current"]["traffic_volume"], result["current"]["avg_speed"]]
            for h in _EXPECTED_HORIZONS:
                values += [result["horizons"][str(h)]["traffic_volume"],
                           result["horizons"][str(h)]["avg_speed"]]
            self.assertTrue(np.all(np.isfinite(values)), f"non-finite forecast for {road_id}")


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------
@unittest.skipUnless(_HAS_MODELS, "prediction model bundle not present")
class TestPerformance(unittest.TestCase):
    """Model-load and prediction latency are measured and bounded (generous)."""

    def test_model_load_and_prediction_latency(self):
        t0 = time.perf_counter()
        service = PredictionService()
        load_seconds = time.perf_counter() - t0
        road = service.roads()[0]
        # warm up, then time a single prediction
        service.predict(road)
        t1 = time.perf_counter()
        n = 5
        for _ in range(n):
            service.predict(road)
        per_prediction = (time.perf_counter() - t1) / n
        # Generous bounds so the test flags only real regressions, not slow CI.
        self.assertLess(load_seconds, 60.0, f"model load took {load_seconds:.1f}s")
        self.assertLess(per_prediction, 2.0, f"per-prediction latency {per_prediction * 1000:.0f} ms")


# ---------------------------------------------------------------------------
# Dashboard integration (headless)
# ---------------------------------------------------------------------------
@unittest.skipUnless(APP_PATH.is_file(), "dashboard app not present")
class TestDashboardViews(unittest.TestCase):
    """Every required dashboard view renders headlessly without error."""

    @classmethod
    def setUpClass(cls):
        try:
            from streamlit.testing.v1 import AppTest  # noqa: F401
        except Exception as exc:  # pragma: no cover - streamlit always installed here
            raise unittest.SkipTest(f"streamlit AppTest unavailable: {exc}")
        cls.titles = _required_view_titles()

    def test_all_required_views_render(self):
        from streamlit.testing.v1 import AppTest

        failures = []
        for title in self.titles:
            at = AppTest.from_file(str(APP_PATH), default_timeout=180)
            at.run()
            if at.exception:
                failures.append((title, [e.value for e in at.exception]))
                continue
            at.sidebar.radio[0].set_value(title)
            at.run()
            if at.exception:
                failures.append((title, [e.value for e in at.exception]))
        self.assertEqual(failures, [], f"views raised exceptions: {failures}")

    def test_navigation_registry_complete(self):
        from dashboard.views import REQUIRED_VIEWS, registered_keys
        registered = set(registered_keys())
        self.assertTrue(set(REQUIRED_VIEWS).issubset(registered))


if __name__ == "__main__":
    unittest.main()
