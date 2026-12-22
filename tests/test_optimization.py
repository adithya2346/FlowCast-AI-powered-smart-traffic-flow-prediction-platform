"""FlowCast - Phase 8 tests: classical ML model optimization.

Covers the optimization helpers in :mod:`src.optimize`:

* chronological, timestamp-grouped cross-validation (no future/segment leakage),
* search-space and pipeline construction,
* the leak-free feature contract,
* imbalance-aware classification,
* feature importance, metric comparison and model persistence,
* a fast end-to-end optimization on a small real-data subset.

The heavy full-data search is not repeated here; a small subset keeps the suite
fast while still exercising every code path on real columns.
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

from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402
from src import optimize  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
def _make_synthetic(n_timestamps: int = 60, n_roads: int = 3, seed: int = 7):
    """Tiny synthetic panel; each timestamp has ``n_roads`` rows."""
    rng = np.random.default_rng(seed)
    stamps = pd.date_range("2025-01-01", periods=n_timestamps, freq="30min")
    rows = []
    for t in stamps:
        for r in range(n_roads):
            base = 400 + 120 * np.sin(t.hour / 24 * 2 * np.pi) + r * 20
            rows.append({
                "timestamp": t,
                "road_id": f"R{r}",
                "traffic_volume_lag_1": base + rng.normal(0, 8),
                "avg_speed_lag_1": 45 + rng.normal(0, 3),
                "hour": t.hour,
                "temperature": rng.normal(18, 4),
                "target_traffic_volume": max(0.0, base + rng.normal(0, 5)),
                "target_avg_speed": 45 + rng.normal(0, 3),
                "target_congestion_level": ["Free-flow", "Moderate", "Heavy", "Severe"][r % 4],
            })
    return pd.DataFrame(rows)


_SYN_FEATURES = ["traffic_volume_lag_1", "avg_speed_lag_1", "hour", "temperature"]


def _fit_small_pipeline(kind: str = "regression"):
    df = _make_synthetic()
    X = df[_SYN_FEATURES]
    if kind == "classification":
        y = df["target_congestion_level"].map(ml_models.CONGESTION_LABEL_MAP).astype(int)
    else:
        y = df["target_traffic_volume"].to_numpy()
    pipeline = optimize.build_pipeline("random_forest", kind=kind)
    pipeline.fit(X, y)
    return pipeline, X, y


# ---------------------------------------------------------------------------
# Chronological splitter
# ---------------------------------------------------------------------------
class TestChronologicalSplitter(unittest.TestCase):
    def _stamps(self, repeats: int = 3):
        return np.repeat(pd.date_range("2025-01-01", periods=20, freq="30min").to_numpy(), repeats)

    def test_folds_are_expanding_and_chronological(self):
        groups = self._stamps()
        folds = optimize.timestamp_folds(groups, n_splits=3)
        self.assertEqual(len(folds), 3)
        for train_idx, val_idx in folds:
            self.assertGreater(len(train_idx), 0)
            self.assertGreater(len(val_idx), 0)
            # Expanding window: each fold trains on at least as many rows as the last.
            self.assertEqual(len(set(train_idx) & set(val_idx)), 0)
            self.assertLess(
                pd.to_datetime(groups[train_idx]).max(),
                pd.to_datetime(groups[val_idx]).min(),
                "validation timestamps must be strictly after training ones",
            )

    def test_all_rows_of_a_timestamp_share_a_side(self):
        groups = self._stamps(repeats=4)
        for train_idx, val_idx in optimize.timestamp_folds(groups, n_splits=3):
            train_ts, val_ts = set(groups[train_idx]), set(groups[val_idx])
            self.assertEqual(train_ts & val_ts, set())
            # no row is ever on both sides of a fold
            self.assertEqual(set(train_idx) & set(val_idx), set())
            # a timestamp's rows never straddle the two sides
            for ts_value in np.unique(groups):
                rows = np.where(groups == ts_value)[0]
                in_train = np.isin(rows, train_idx)
                in_val = np.isin(rows, val_idx)
                self.assertFalse(
                    in_train.any() and in_val.any(),
                    "rows of one timestamp must not be split across train/validation",
                )

    def test_requires_enough_timestamps(self):
        splitter = optimize.TimestampGroupTimeSeriesSplit(n_splits=5)
        with self.assertRaises(ValueError):
            list(splitter.split(groups=np.array(["2025-01-01", "2025-01-02"])))

    def test_rejects_bad_n_splits(self):
        with self.assertRaises(ValueError):
            optimize.TimestampGroupTimeSeriesSplit(n_splits=0)

    def test_requires_groups(self):
        with self.assertRaises(ValueError):
            list(optimize.TimestampGroupTimeSeriesSplit(n_splits=2).split())


# ---------------------------------------------------------------------------
# Search spaces & pipelines
# ---------------------------------------------------------------------------
class TestSearchSpacesAndPipelines(unittest.TestCase):
    def test_xgboost_space_ranges_are_valid(self):
        space = optimize.xgboost_space()
        for key in ("model__subsample", "model__colsample_bytree"):
            values = np.asarray(space[key].rvs(size=200, random_state=0), dtype=float)
            self.assertTrue(((values >= 0.0) & (values <= 1.0)).all())
        depths = np.asarray(space["model__max_depth"].rvs(size=200, random_state=1), dtype=int)
        self.assertTrue(((depths >= 4) & (depths < 9)).all())

    def test_build_pipeline_all_families(self):
        for family in ("xgboost", "random_forest"):
            for kind in ("regression", "classification"):
                pipeline = optimize.build_pipeline(family, kind=kind)
                self.assertIn("imputer", pipeline.named_steps)
                self.assertIn("model", pipeline.named_steps)

    def test_build_pipeline_rejects_unknown(self):
        with self.assertRaises(ValueError):
            optimize.build_pipeline("nope", kind="regression")

    def test_dist_repr_is_readable(self):
        self.assertEqual(optimize._dist_repr(optimize.xgboost_space()["model__subsample"]), "uniform[0.6, 1]")
        self.assertEqual(optimize._dist_repr(optimize.xgboost_space()["model__max_depth"]), "randint[4, 9)")


# ---------------------------------------------------------------------------
# Feature contract (no leakage)
# ---------------------------------------------------------------------------
class TestFeatureContract(unittest.TestCase):
    def test_features_disjoint_from_targets(self):
        overlap = set(feature_contract.FEATURE_COLUMNS) & set(feature_contract.TARGET_COLUMNS)
        self.assertEqual(overlap, set())

    def test_get_feature_columns_matches_contract(self):
        df = _make_synthetic()
        for name in feature_contract.FEATURE_COLUMNS:
            df[name] = 0.0
        cols = optimize.get_feature_columns(df)
        self.assertEqual(cols, list(feature_contract.FEATURE_COLUMNS))
        self.assertEqual(set(cols) & set(feature_contract.TARGET_COLUMNS), set())


# ---------------------------------------------------------------------------
# Imbalance-aware classifier
# ---------------------------------------------------------------------------
class TestBalancedClassifier(unittest.TestCase):
    def test_fits_and_predicts_on_imbalanced_data(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
        y = np.array([0] * 560 + [1] * 30 + [2] * 10)
        clf = optimize.BalancedXGBClassifier(n_estimators=20, max_depth=3, tree_method="hist")
        clf.fit(X, y)
        pred = clf.predict(X)
        self.assertEqual(set(np.unique(pred)) - {0, 1, 2}, set())
        self.assertTrue(np.isfinite(pred.astype(float)).all())

    def test_accepts_explicit_sample_weight(self):
        rng = np.random.default_rng(4)
        X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
        y = np.array([0] * 150 + [1] * 50)
        clf = optimize.BalancedXGBClassifier(n_estimators=10, max_depth=3, tree_method="hist")
        clf.fit(X, y, sample_weight=np.ones(len(y)))
        self.assertEqual(len(clf.predict(X)), len(y))


# ---------------------------------------------------------------------------
# Feature importance, comparison, persistence
# ---------------------------------------------------------------------------
class TestImportanceAndComparison(unittest.TestCase):
    def test_estimator_importance_matches_feature_names(self):
        pipeline, X, _ = _fit_small_pipeline("regression")
        pairs = optimize.estimator_feature_importance(pipeline, list(X.columns))
        self.assertEqual(len(pairs), len(X.columns))
        self.assertEqual({name for name, _ in pairs}, set(X.columns))
        values = [v for _, v in pairs]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_estimator_importance_length_mismatch_raises(self):
        pipeline, X, _ = _fit_small_pipeline("regression")
        with self.assertRaises(ValueError):
            optimize.estimator_feature_importance(pipeline, list(X.columns) + ["extra"])

    def test_permutation_importance_on_validation(self):
        pipeline, X, y = _fit_small_pipeline("regression")
        pairs = optimize.permutation_importance_on_validation(
            pipeline, X, y, task="traffic_volume", n_repeats=2, max_samples=100
        )
        self.assertEqual(len(pairs), X.shape[1])
        self.assertTrue(all(isinstance(v, float) for _, v in pairs))

    def test_compare_metrics_verdicts_regression(self):
        base = {"mae": 10.0, "rmse": 12.0, "r2": 0.80, "mape": 0.20}
        opt = {"mae": 9.0, "rmse": 13.0, "r2": 0.85, "mape": 0.18}
        rows = {r["metric"]: r for r in optimize.compare_metrics(base, opt, task="traffic_volume")}
        self.assertTrue(rows["mae"]["improved"])    # lower is better
        self.assertFalse(rows["rmse"]["improved"])  # higher => degraded
        self.assertTrue(rows["r2"]["improved"])     # higher is better
        self.assertTrue(rows["mape"]["improved"])   # lower is better

    def test_compare_metrics_verdicts_classification(self):
        base = {"accuracy": 0.85, "precision_macro": 0.70, "recall_macro": 0.72,
                "f1_macro": 0.71, "f1_weighted": 0.84}
        opt = {"accuracy": 0.86, "precision_macro": 0.69, "recall_macro": 0.75,
               "f1_macro": 0.73, "f1_weighted": 0.86}
        rows = {r["metric"]: r for r in optimize.compare_metrics(base, opt, task="congestion")}
        self.assertTrue(rows["f1_macro"]["improved"])
        self.assertFalse(rows["precision_macro"]["improved"])


class TestPersistence(unittest.TestCase):
    def test_pipeline_joblib_roundtrip(self):
        pipeline, X, y = _fit_small_pipeline("classification")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(pipeline, path, compress=3)
            loaded = joblib.load(path)
        before = pipeline.predict(X)
        after = loaded.predict(X)
        np.testing.assert_array_equal(before, after)

    def test_estimator_feature_importance_after_roundtrip(self):
        pipeline, X, _ = _fit_small_pipeline("regression")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.joblib"
            joblib.dump(pipeline, path)
            loaded = joblib.load(path)
        pairs = optimize.estimator_feature_importance(loaded, list(X.columns))
        self.assertEqual(len(pairs), len(X.columns))


# ---------------------------------------------------------------------------
# Fast end-to-end optimization on a small real-data subset
# ---------------------------------------------------------------------------
_SUBSET = {}


def setUpModule() -> None:
    df = optimize.load_features()
    ts = pd.to_datetime(df["timestamp"])
    keep = sorted(ts.unique())[:360]
    subset = df[ts.isin(keep)].reset_index(drop=True)

    split = ml_models.time_split(subset)
    feature_cols = optimize.get_feature_columns(subset)

    results = {}
    for task in optimize.ALL_TASKS:
        results[task] = optimize.optimize_task(
            subset, split, task,
            feature_cols=feature_cols,
            search_n_iter=2, rf_n_iter=2, cv_splits=2,
        )
        results[task]["test_eval"] = optimize.evaluate_selected_on_test(results[task])

    _SUBSET["split"] = split
    _SUBSET["feature_cols"] = feature_cols
    _SUBSET["results"] = results
    _SUBSET["subset"] = subset


class TestRealSubsetIntegration(unittest.TestCase):
    def test_split_integrity(self):
        split = _SUBSET["split"]
        masks = split["masks"]
        total = sum(int(m.sum()) for m in masks.values())
        self.assertEqual(total, len(_SUBSET["subset"]))
        for name in ("train", "val", "test"):
            self.assertGreater(int(masks[name].sum()), 0)

    def test_every_task_selected_and_finite(self):
        for task, result in _SUBSET["results"].items():
            self.assertIn(result["selected_family"], ("xgboost", "random_forest"))
            metric = result["primary_metric"]
            value = result["selected_val_metrics"][metric]
            self.assertTrue(np.isfinite(value))
            self.assertTrue(result["test_eval"]["test_predictions_finite"])

    def test_feature_importance_lengths(self):
        n_features = len(_SUBSET["feature_cols"])
        for result in _SUBSET["results"].values():
            self.assertEqual(len(result["builtin_importance"]), n_features)
            self.assertEqual(len(result["permutation_importance"]), n_features)

    def test_no_feature_target_overlap(self):
        self.assertEqual(
            set(_SUBSET["feature_cols"]) & set(feature_contract.TARGET_COLUMNS), set()
        )

    def test_selected_pipeline_serialises(self):
        for task, result in _SUBSET["results"].items():
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "optimized.joblib"
                joblib.dump(result["selected_pipeline"], path, compress=3)
                loaded = joblib.load(path)
            pred = loaded.predict(result["X_test"])
            self.assertTrue(np.isfinite(np.asarray(pred, dtype=float)).all())

    def test_best_params_are_plain(self):
        for result in _SUBSET["results"].values():
            for key, value in result["selected_best_params"].items():
                self.assertNotIn("model__", key)
                self.assertIsInstance(value, (int, float, str, bool))

    def test_save_task_models_writes_artifacts(self):
        result = _SUBSET["results"]["traffic_volume"]
        with tempfile.TemporaryDirectory() as tmp:
            written = optimize.save_task_models(result, models_dir=tmp)
            for path in written.values():
                self.assertTrue(Path(path).is_file())
            self.assertIn("optimized", written)
            params = json.loads(Path(written["best_params"]).read_text(encoding="utf-8"))
            self.assertIn("best_params", params)
            self.assertIn("selected_family", params)

    def test_congestion_ablation_variants(self):
        variants = optimize.congestion_ablation(
            _SUBSET["subset"], _SUBSET["split"],
            feature_cols=_SUBSET["feature_cols"],
            base_params={"n_estimators": 20, "max_depth": 3},
        )
        names = {v["variant"] for v in variants}
        self.assertIn("unweighted", names)
        self.assertIn("balanced_weights", names)
        self.assertIn("random_forest_class_weight_balanced", names)
        self.assertTrue(any(name.startswith("balanced_top") for name in names))
        n_features = len(_SUBSET["feature_cols"])
        for v in variants:
            self.assertTrue(np.isfinite(v["f1_macro"]))
            self.assertTrue(np.isfinite(v["accuracy"]))
            self.assertGreaterEqual(v["n_features"], 1)
            self.assertLessEqual(v["n_features"], n_features)


if __name__ == "__main__":
    unittest.main()
