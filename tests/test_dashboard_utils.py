"""Phase 13 tests for the FlowCast dashboard utilities.

Run with the project virtual environment::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

These tests exercise the *pure* dashboard helpers (data aggregation, Plotly
figure builders and export helpers) using small synthetic frames, so no real
100 MB dataset, trained model or Streamlit server is required.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import data, exports, figures  # noqa: E402
from dashboard.views import NAV, REQUIRED_VIEWS, load_view  # noqa: E402


def _frame() -> pd.DataFrame:
    """A small synthetic observed dataset with the columns the views use."""
    rows = []
    for hour in range(4):
        for i, road in enumerate(("NL-001", "NL-002")):
            rows.append({
                "road_id": road,
                "road_name": f"Segment {road}",
                "timestamp": f"2025-01-01 {hour:02d}:00:00",
                "hour": hour,
                "day_of_week": 2,
                "traffic_volume": 100.0 * (hour + 1) + i * 50,
                "avg_speed": 50.0 - 5 * hour + i,
                "occupancy": 20.0 + hour,
                "congestion_level": ("Free-flow", "Moderate", "Heavy", "Severe")[hour],
                "travel_time": 2.0 + hour,
                "accident_count": 0 if hour < 3 else 1,
                "weather_condition": "Clear" if hour % 2 else "Rain",
                "temperature": 10.0 + hour,
                "rainfall": 0.0 if hour % 2 else 2.0,
                "visibility": 8.0,
            })
    return pd.DataFrame(rows)


class TestDataHelpers(unittest.TestCase):
    """Aggregation helpers operate purely on the frame passed in."""

    def setUp(self) -> None:
        self.df = _frame()

    def test_road_options_and_names(self) -> None:
        self.assertEqual(data.road_options(self.df), ["NL-001", "NL-002"])
        names = data.road_names(self.df)
        self.assertEqual(names["NL-001"], "Segment NL-001")

    def test_latest_timestamp(self) -> None:
        self.assertEqual(data.latest_timestamp(self.df), "2025-01-01T03:00:00")

    def test_road_summary(self) -> None:
        summary = data.road_summary(self.df)
        self.assertEqual(set(summary["road_id"]), {"NL-001", "NL-002"})
        self.assertIn("share_Severe", " ".join(summary.columns))

    def test_congestion_share_sums_to_one(self) -> None:
        share = data.congestion_share(self.df)
        self.assertAlmostEqual(float(share["share"].sum()), 1.0, places=6)

    def test_profiles_are_complete(self) -> None:
        hourly = data.hourly_profile(self.df)
        self.assertEqual(len(hourly), 24)
        dow = data.dow_profile(self.df)
        self.assertEqual(len(dow), 7)

    def test_heatmap_matrix_shape(self) -> None:
        matrix = data.heatmap_matrix(self.df, by="hour")
        self.assertEqual(matrix.shape[0], 2)
        self.assertIn(0, matrix.columns)

    def test_timeline_sorted(self) -> None:
        tl = data.timeline(self.df, road_id="NL-001")
        self.assertTrue(tl["timestamp"].is_monotonic_increasing)


class TestFigureBuilders(unittest.TestCase):
    """Every builder returns a Plotly figure for valid inputs."""

    def setUp(self) -> None:
        self.df = _frame()

    def test_timelines_and_bars(self) -> None:
        tl = data.timeline(self.df, road_id="NL-001")
        for fig in (
            figures.volume_timeline(tl),
            figures.speed_timeline(tl),
            figures.profile_bar(data.hourly_profile(self.df), x="hour"),
            figures.congestion_share_bar(data.congestion_share(self.df)),
            figures.road_bar(data.road_summary(self.df), metric="traffic_volume"),
        ):
            self.assertIsInstance(fig, go.Figure)

    def test_heatmaps(self) -> None:
        matrix = data.heatmap_matrix(self.df, by="hour")
        self.assertIsInstance(figures.congestion_heatmap(matrix), go.Figure)
        self.assertIsInstance(
            figures.confusion_heatmap([[1, 0], [0, 1]], ["a", "b"]), go.Figure
        )

    def test_forecast_and_confidence(self) -> None:
        fig = figures.forecast_fan([30, 60, 90, 120], [100, 110, 120, 130],
                                   lower=[90, 95, 100, 105], upper=[110, 125, 140, 155])
        self.assertIsInstance(fig, go.Figure)
        self.assertIsInstance(
            figures.horizon_lines([30, 60], {"volume": [1, 2]}), go.Figure
        )

    def test_model_and_weather(self) -> None:
        self.assertIsInstance(
            figures.model_bar(["xgboost", "gru"], [55.0, 54.0], best="gru"), go.Figure
        )
        self.assertIsInstance(
            figures.importance_bar([("f1", 0.5), ("f2", 0.2)]), go.Figure
        )
        self.assertIsInstance(
            figures.pred_vs_actual([1, 2, 3], [1.1, 1.9, 3.2]), go.Figure
        )
        self.assertIsInstance(figures.residual_hist([0.1, -0.2, 0.3]), go.Figure)
        self.assertIsInstance(
            figures.timing_bar(["a", "b"], [1.0, 2.0], [0.1, 0.2]), go.Figure
        )
        self.assertIsInstance(
            figures.weather_box(self.df, category="weather_condition", metric="traffic_volume"),
            go.Figure,
        )
        self.assertIsInstance(
            figures.weather_scatter(self.df, x="rainfall", y="avg_speed"), go.Figure
        )


class TestExports(unittest.TestCase):
    """Export helpers produce usable byte payloads."""

    def test_csv_roundtrip(self) -> None:
        df = _frame()[["road_id", "traffic_volume"]]
        payload = exports.to_csv_bytes(df)
        self.assertTrue(payload.startswith(b"road_id"))

    def test_markdown_report(self) -> None:
        sections = [exports.ReportSection("Metrics", lines=["rmse 54.1"], table=_frame().head(2))]
        text = exports.render_markdown("FlowCast", sections, subtitle="test")
        self.assertIn("# FlowCast", text)
        self.assertIn("## Metrics", text)
        self.assertIn("rmse 54.1", text)

    def test_pdf_report(self) -> None:
        sections = [exports.ReportSection("Metrics", lines=["x" * 400], table=_frame())]
        payload = exports.render_pdf("FlowCast", sections, subtitle="test")
        self.assertGreater(len(payload), 1000)
        self.assertTrue(payload.startswith(b"%PDF"))


class TestNavigation(unittest.TestCase):
    """The navigation registry stays consistent with the required view set."""

    def test_required_views_registered(self) -> None:
        keys = {opt["key"] for opt in NAV}
        self.assertTrue(set(REQUIRED_VIEWS).issubset(keys))

    def test_keys_are_unique(self) -> None:
        keys = [opt["key"] for opt in NAV]
        self.assertEqual(len(keys), len(set(keys)))

    def test_overview_always_available(self) -> None:
        self.assertIsNotNone(load_view("overview"))


if __name__ == "__main__":
    unittest.main()
