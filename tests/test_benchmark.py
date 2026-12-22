"""Phase 11 tests for the classical-vs-deep-learning benchmarking module.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

These tests cover the pure, fast helpers only: timing, residual analysis, the
Phase 10 reference loader, best-model/improvement arithmetic, the fair
matched-test-row alignment (the core Phase 11 guarantee) and report assembly.
The full benchmark pipeline (which retrains every contender) is exercised by
running ``python -m src.benchmark`` and is not run inside the test suite.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import benchmark, ml_models  # noqa: E402


def _synthetic(n_ts: int = 100, roads=("NL-001", "NL-002"), seed: int = 0) -> pd.DataFrame:
    """Small deterministic frame with contiguous 30-minute steps per road."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=n_ts, freq="30min")
    rows = []
    for road in roads:
        for t in timestamps:
            level = float(rng.normal(400, 50))
            rows.append({
                "road_id": road,
                "timestamp": t,
                "hour": t.hour,
                "minute": t.minute,
                "is_weekend": int(t.day_of_week >= 5),
                "traffic_volume_lag_1": level + float(rng.normal(0, 5)),
                "avg_speed_lag_1": float(rng.normal(45, 5)),
                "target_traffic_volume": level,
                "target_avg_speed": float(rng.normal(45, 5)),
            })
    return pd.DataFrame(rows)


class TimingTests(unittest.TestCase):
    def test_returns_output_and_non_negative_time(self):
        calls = {"n": 0}

        def fn():
            calls["n"] += 1
            return np.array([1.0, 2.0, 3.0])

        best, out = benchmark.time_inference(fn, repeats=3)
        self.assertEqual(calls["n"], 3)
        self.assertGreaterEqual(best, 0.0)
        np.testing.assert_allclose(out, [1.0, 2.0, 3.0])


class ResidualTests(unittest.TestCase):
    def test_residual_statistics_basic(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 2.0])
        stats = benchmark.residual_statistics(y_true, y_pred)
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["mean"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(stats["median"], 0.0, places=6)
        self.assertEqual(stats["skew_sign"], {"positive": 1, "negative": 0, "zero": 2})

    def test_worst_residuals_ordering(self):
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, -5.0, 2.0])
        rows = benchmark.worst_residuals(
            y_true, y_pred, timestamp=["a", "b", "c"], road_id=[1, 2, 3], top=2,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["road_id"], "2")  # |residual| = 5 is largest
        self.assertAlmostEqual(rows[0]["residual"], 5.0, places=6)


class ImprovementTests(unittest.TestCase):
    def test_improvement_pct(self):
        self.assertAlmostEqual(benchmark._improvement_pct(100.0, 90.0), 10.0, places=6)
        self.assertAlmostEqual(benchmark._improvement_pct(100.0, 110.0), -10.0, places=6)
        self.assertEqual(benchmark._improvement_pct(0.0, 5.0), 0.0)


class ReferenceLoaderTests(unittest.TestCase):
    def test_missing_file_returns_empty(self):
        self.assertEqual(benchmark.load_phase10_reference(Path("does_not_exist.json")), {})

    def test_reads_rmse_per_arch(self):
        payload = {
            "results": {
                "traffic_volume": {
                    "lstm": {"test": {"rmse": 52.9}},
                    "gru": {"test": {"rmse": 52.5}},
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            ref = benchmark.load_phase10_reference(path)
        self.assertAlmostEqual(ref["traffic_volume"]["gru"], 52.5, places=6)


class MatchedRowsTests(unittest.TestCase):
    def test_alignment_is_exact(self):
        df = _synthetic()
        feature_cols = ml_models.get_feature_columns(df)
        split = ml_models.time_split(df)

        matched = benchmark.matched_test_rows(df, split, "traffic_volume", feature_cols)
        self.assertGreater(matched["n_test"], 0)

        window_end = matched["window_end"]
        # Target values used must equal the dataset rows at the window ends.
        np.testing.assert_allclose(
            matched["y_true"], df["target_traffic_volume"].to_numpy()[window_end]
        )
        # The classical feature frame must be exactly the same rows.
        Xc = matched["X_test_classical"]
        for col in feature_cols:
            np.testing.assert_allclose(Xc[col].to_numpy(), df[col].to_numpy()[window_end])

    def test_training_partition_is_chronological(self):
        df = _synthetic()
        split = ml_models.time_split(df)
        part = benchmark.training_partition(df, split, "avg_speed")
        self.assertEqual(part["n_train"], int(split["masks"]["train"].sum()))
        self.assertEqual(len(part["y_train"]), part["n_train"])


class PublicEntryTests(unittest.TestCase):
    def test_private_keys_dropped(self):
        entry = {"name": "gru", "test_metrics": {"rmse": 1.0}, "_model": object(), "_history": [1]}
        public = benchmark._public_entry(entry)
        self.assertNotIn("_model", public)
        self.assertNotIn("_history", public)
        self.assertEqual(public["name"], "gru")


class VerdictTests(unittest.TestCase):
    @staticmethod
    def _task(imp: float) -> dict:
        return {
            "best_dl_label": "GRU", "best_dl_rmse": 50.0,
            "best_classical_label": "XGBoost", "best_classical_rmse": 50.0,
            "dl_improvement_pct": imp,
        }

    def test_marginal(self):
        verdict = benchmark._build_verdict({"traffic_volume": self._task(0.4)})
        self.assertIn("marginal", verdict.lower())

    def test_meaningful(self):
        verdict = benchmark._build_verdict({"traffic_volume": self._task(2.5)})
        self.assertIn("genuinely helps", verdict.lower())

    def test_no_improvement(self):
        verdict = benchmark._build_verdict({"traffic_volume": self._task(-1.0)})
        self.assertIn("does not improve", verdict.lower())


def _synthetic_payload() -> dict:
    def entry(name: str) -> dict:
        return {
            "name": name, "label": benchmark.CONTENDER_LABEL[name],
            "family": benchmark.CONTENDER_FAMILY[name],
            "train_seconds": 1.0, "inference_seconds": 0.01, "ms_per_1k": 0.5,
            "test_metrics": {"mae": 1.0, "rmse": 2.0, "r2": 0.9, "mape": 0.1, "n": 10},
            "residuals": {"mean": 0.0, "median": 0.0, "std": 1.0, "p05": -1.0, "p95": 1.0},
            "worst_residuals": [{"timestamp": "t", "road_id": "r",
                                 "actual": 1.0, "predicted": 0.0, "residual": 1.0}],
            "extra": {},
        }

    task = {
        "task": "traffic_volume", "target": "target_traffic_volume", "n_test": 10,
        "entries": [entry(n) for n in ("xgboost", "random_forest", "lstm", "gru")],
        "best_classical": "xgboost", "best_classical_label": "XGBoost", "best_classical_rmse": 2.0,
        "best_dl": "gru", "best_dl_label": "GRU", "best_dl_rmse": 1.9,
        "best_overall": "gru", "best_overall_label": "GRU", "dl_improvement_pct": 5.0,
        "phase10_reference": {"lstm": 2.0, "gru": 1.9},
    }
    return {
        "phase": 11, "torch_version": "2.16.0+cpu",
        "contenders": ["xgboost", "random_forest", "lstm", "gru"],
        "task_order": ["traffic_volume"],
        "split": {
            "n_timestamps_by_split": {"train": 1, "val": 1, "test": 1},
            "time_span": {"train": ["a", "b"], "val": ["b", "c"], "test": ["c", "d"]},
        },
        "tasks": {"traffic_volume": task},
        "verdict": "Verdict text.",
        "figures": {"traffic_volume_pred_vs_actual": "x.png"},
        "final_models": {"traffic_volume": {"weights": "models/final/deep_learning/traffic_volume/gru.pt"}},
    }


class ReportTests(unittest.TestCase):
    def test_report_has_key_sections(self):
        report = benchmark.build_report_markdown(_synthetic_payload())
        for heading in (
            "# FlowCast — Phase 11",
            "## 2. Fair-comparison protocol",
            "## 6. Timing comparison",
            "## 7. Does deep learning genuinely help?",
            "## 9. Saved artifacts",
        ):
            self.assertIn(heading, report)

    def test_report_lists_all_contenders(self):
        report = benchmark.build_report_markdown(_synthetic_payload())
        for label in ("XGBoost", "Random Forest", "LSTM", "GRU"):
            self.assertIn(label, report)


if __name__ == "__main__":
    unittest.main()
