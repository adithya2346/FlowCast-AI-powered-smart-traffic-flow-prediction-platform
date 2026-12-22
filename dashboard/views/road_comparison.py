"""FlowCast dashboard - Road Comparison view (Phase 15).

VIEW 4 - side-by-side comparison of several road segments on predicted traffic
volume, average speed, congestion, estimated travel time and accident-risk
probability at a chosen forecast horizon.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures, theme


def render() -> None:
    """Render the Road Comparison view."""
    cards.section(
        "Road comparison",
        "Compare selected segments at a chosen forecast horizon (historical-state model output).",
    )
    try:
        df = data.features()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return

    roads = data.road_options(df)
    names = data.road_names(df)
    horizons = list(manifest.get("horizons", [30, 60, 90, 120]))

    c1, c2 = st.columns([2.4, 1])
    with c1:
        selected = st.multiselect(
            "Road segments", roads, default=roads[:3],
            format_func=lambda r: f"{r} - {names.get(str(r), r)}", key="cmp_roads",
        )
    with c2:
        horizon = st.selectbox("Forecast horizon", horizons,
                               index=horizons.index(60) if 60 in horizons else 0,
                               format_func=lambda h: f"+{h} min", key="cmp_horizon")

    if not selected:
        cards.notice("Select at least one road segment to compare.")
        return

    try:
        forecast = data.forecast_all()
    except Exception as exc:
        cards.notice(f"Forecast unavailable: {exc}")
        return

    table = _comparison_table(forecast, selected, names, horizon)
    if table.empty:
        cards.notice("No predictions available for the selected segments.")
        return

    cards.pill_row([(f"Road {r}", theme.ACCENT) for r in selected])
    st.dataframe(table, use_container_width=True, hide_index=True)

    # --- metric charts ----------------------------------------------------
    specs = [
        ("pred_volume", "traffic_volume", "Predicted volume (veh/30m)", theme.ACCENT),
        ("pred_speed", "avg_speed", "Predicted speed (km/h)", theme.INFO),
        ("pred_travel_min", "travel_time_min", "Estimated travel time (min)", theme.WARNING),
        ("accident_risk", "accident_risk_probability", "Accident-risk probability", theme.DANGER),
    ]
    for start in range(0, len(specs), 2):
        cols = st.columns(2)
        for col, (src, metric, title, color) in zip(cols, specs[start:start + 2]):
            with col:
                frame = table[["road_id", src]].rename(columns={src: metric})
                st.plotly_chart(
                    figures.road_bar(frame, metric=metric, title=f"{title} (+{horizon} min)",
                                     color=color),
                    use_container_width=True,
                )

    # --- congestion comparison -------------------------------------------
    cards.section("Congestion comparison", f"Forecast congestion at +{horizon} min.")
    frame = table[["road_id", "pred_congestion", "congestion_severity"]].copy()
    cards.pill_row([
        (f"{row.road_id}: {row.pred_congestion}", theme.congestion_color(row.pred_congestion))
        for row in frame.itertuples(index=False)
    ])
    severity = table[["road_id", "congestion_severity"]].rename(
        columns={"congestion_severity": "severity"})
    st.plotly_chart(
        figures.road_bar(severity, metric="severity", title="Forecast congestion severity (0-3)",
                         color=theme.WARNING),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _comparison_table(forecast: Dict[str, dict], selected: List[str], names: Dict[str, str],
                      horizon: int) -> pd.DataFrame:
    """Build the side-by-side comparison table for the selected segments."""
    rows = []
    for road in selected:
        result = forecast.get(road)
        if not result:
            continue
        current = result["current"]
        future = result["horizons"][str(horizon)]
        rows.append({
            "road_id": road,
            "road_name": names.get(str(road), road),
            "obs_volume": _r(current.get("traffic_volume"), 1),
            "obs_speed": _r(current.get("avg_speed"), 2),
            "obs_congestion": current.get("congestion_label"),
            "pred_volume": _r(future.get("traffic_volume"), 1),
            "pred_speed": _r(future.get("avg_speed"), 2),
            "pred_congestion": future.get("congestion_label"),
            "congestion_severity": data.CONGESTION_LABEL_MAP.get(future.get("congestion_label")),
            "pred_travel_min": _r(future.get("travel_time_min"), 2),
            "accident_risk": _r(current.get("accident_risk_probability"), 4),
        })
    return pd.DataFrame(rows)


def _r(value, digits: int):
    return None if value is None else round(float(value), digits)
