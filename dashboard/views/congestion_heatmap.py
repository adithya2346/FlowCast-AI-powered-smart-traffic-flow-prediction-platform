"""FlowCast dashboard - Congestion Heatmap view (Phase 15).

VIEW 3 - congestion severity across all 25 road segments: observed
road x time-bucket patterns, forecast congestion per horizon, and severity
indicators.

Future congestion has no ground-truth labels in the dataset; forecast congestion
is derived from the predicted speed via the documented speed-centre rule.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures, theme

_DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
_BUCKETS = {"hour": "Hour of day", "day_of_week": "Day of week"}


def render() -> None:
    """Render the Congestion Heatmap view."""
    cards.section(
        "Congestion heatmap",
        "Observed and forecast congestion severity for all 25 segments.",
    )
    try:
        df = data.features()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return

    horizons = list(manifest.get("horizons", [30, 60, 90, 120]))

    # --- observed congestion mix -----------------------------------------
    share = data.congestion_share(df)
    if not share.empty:
        lookup = {row["congestion_level"]: row["share"] for _, row in share.iterrows()}
        cards.kpi_row([
            {"label": f"{name} share", "value": lookup.get(name, 0.0) * 100.0, "unit": "%",
             "delta": "observed"}
            for name in theme.CONGESTION_ORDER
        ])

    # --- observed heatmap -------------------------------------------------
    c1, c2 = st.columns([1.2, 1])
    with c1:
        bucket = st.selectbox("Observed time bucket", list(_BUCKETS),
                              format_func=lambda b: _BUCKETS[b], key="heat_bucket")
    with c2:
        horizon = st.selectbox("Forecast horizon", horizons,
                               index=horizons.index(60) if 60 in horizons else 0,
                               format_func=lambda h: f"+{h} min", key="heat_horizon")

    matrix = data.heatmap_matrix(df, by=bucket)
    if bucket == "day_of_week" and not matrix.empty:
        matrix.columns = [_DAY_NAMES.get(int(c), str(c)) for c in matrix.columns]
    if matrix.empty:
        cards.notice("No congestion observations available.")
    else:
        st.plotly_chart(
            figures.congestion_heatmap(
                matrix, title=f"Observed congestion by road and {_BUCKETS[bucket].lower()}"),
            use_container_width=True,
        )

    # --- forecast congestion ---------------------------------------------
    cards.section("Forecast congestion", f"Model-derived severity, +{horizon} min (from predicted speed).")
    try:
        forecast = data.forecast_all()
    except Exception as exc:
        cards.notice(f"Forecast unavailable: {exc}")
        return

    fmat = _forecast_matrix(forecast)
    if not fmat.empty:
        st.plotly_chart(
            figures.congestion_heatmap(fmat, title="Forecast congestion by horizon"),
            use_container_width=True,
        )

    labels = [_horizon_label(forecast[r], horizon) for r in forecast]
    counts = pd.Series(labels).value_counts()
    dist = pd.DataFrame({
        "congestion_level": list(theme.CONGESTION_ORDER),
        "count": [int(counts.get(name, 0)) for name in theme.CONGESTION_ORDER],
    })
    dist["share"] = dist["count"] / max(int(dist["count"].sum()), 1)

    c3, c4 = st.columns([1.1, 1])
    with c3:
        st.plotly_chart(
            figures.congestion_share_bar(dist, title=f"Forecast severity distribution (+{horizon} min)"),
            use_container_width=True,
        )
    with c4:
        cards.section("Severity indicators")
        cards.pill_row([
            (f"{name}: {int(counts.get(name, 0))}/{len(labels)}", theme.congestion_color(name))
            for name in theme.CONGESTION_ORDER
        ])
        cards.caption("Counts of segments per forecast congestion class at the selected horizon.")

    with st.expander("Forecast congestion by segment (table)"):
        st.dataframe(_forecast_table(forecast, horizons), use_container_width=True, hide_index=True)

    cards.notice(
        "Forecast congestion is derived from the predicted average speed using the "
        "training-median speed centres; the dataset contains no future congestion labels.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _forecast_matrix(forecast: Dict[str, dict]) -> pd.DataFrame:
    """Road x horizon matrix of forecast congestion severity (0-3)."""
    rows = {}
    horizons = None
    for road, result in forecast.items():
        horizons = result["horizon_order"]
        rows[road] = {
            f"+{h}m": float(data.CONGESTION_LABEL_MAP.get(
                result["horizons"][str(h)]["congestion_label"], float("nan")))
            for h in horizons
        }
    if horizons is None:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _forecast_table(forecast: Dict[str, dict], horizons) -> pd.DataFrame:
    rows = []
    for road, result in sorted(forecast.items()):
        row = {"road_id": road}
        for h in horizons:
            row[f"+{h}m"] = result["horizons"][str(h)]["congestion_label"]
        rows.append(row)
    return pd.DataFrame(rows)


def _horizon_label(result: dict, horizon: int) -> str:
    return result["horizons"][str(horizon)]["congestion_label"]
