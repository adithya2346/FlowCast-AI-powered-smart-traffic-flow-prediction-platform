"""FlowCast dashboard - Historical Trends view (Phase 14).

VIEW 2 - historical, observed traffic patterns only (no model predictions here):
traffic volume and average speed over time, hourly and daily patterns,
congestion mix and road-wise comparison.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures

_ALL = "All roads"
_DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}


def render() -> None:
    """Render the Historical Trends view."""
    cards.section(
        "Historical trends",
        "Observed dataset patterns - these are measurements, not model predictions.",
    )
    try:
        df = data.features()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return

    roads = [_ALL] + data.road_options(df)
    names = data.road_names(df)

    c1, c2, c3 = st.columns([2, 1.4, 1.2])
    with c1:
        road = st.selectbox(
            "Road segment", roads,
            format_func=lambda r: r if r == _ALL else f"{r} - {names.get(str(r), r)}",
            key="trend_road",
        )
    with c2:
        metric = st.selectbox(
            "Metric", ["traffic_volume", "avg_speed"],
            format_func=lambda m: "Traffic volume" if m == "traffic_volume" else "Average speed",
            key="trend_metric",
        )
    with c3:
        freq = st.selectbox("Aggregation", ["30-min", "Hourly", "Daily"], index=1, key="trend_freq")

    road_id: Optional[str] = None if road == _ALL else road
    scope = df if road_id is None else df[df["road_id"].astype(str) == road_id]

    # --- timeline ---------------------------------------------------------
    series = _series(df, road_id, metric, freq)
    if series.empty:
        cards.notice("No observations for the selected scope.")
    else:
        fig = (figures.volume_timeline(series, title=f"{_label(metric)} - {freq}")
               if metric == "traffic_volume"
               else figures.speed_timeline(series, title=f"{_label(metric)} - {freq}"))
        st.plotly_chart(fig, use_container_width=True)

    # --- hourly / daily profiles -----------------------------------------
    p1, p2 = st.columns(2)
    with p1:
        hourly = data.hourly_profile(df, metric=metric, road_id=road_id)
        st.plotly_chart(
            figures.profile_bar(hourly, x="hour", title=f"Hourly pattern - {_label(metric)}",
                                x_title="hour of day", y_title=metric),
            use_container_width=True,
        )
    with p2:
        dow = data.dow_profile(df, metric=metric, road_id=road_id)
        if not dow.empty:
            dow = dow.assign(day=dow["day_of_week"].map(_DAY_NAMES))
        st.plotly_chart(
            figures.profile_bar(dow, x="day", title=f"Daily pattern - {_label(metric)}",
                                x_title="", y_title=metric),
            use_container_width=True,
        )

    # --- congestion mix + road comparison --------------------------------
    c4, c5 = st.columns(2)
    with c4:
        st.plotly_chart(
            figures.congestion_share_bar(data.congestion_share(scope),
                                         title="Observed congestion mix"),
            use_container_width=True,
        )
    with c5:
        summary = data.road_summary(df)
        st.plotly_chart(
            figures.road_bar(summary, metric=metric, title=f"Road-wise {_label(metric)}",
                             top=25),
            use_container_width=True,
        )

    with st.expander("Road summary (table)"):
        st.dataframe(data.road_summary(df), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _series(df: pd.DataFrame, road_id: Optional[str], metric: str, freq: str) -> pd.DataFrame:
    """Observed metric time series for a road (or all roads) at a chosen grain."""
    if metric not in df.columns:
        return pd.DataFrame(columns=["timestamp", metric])
    sub = df if road_id is None else df[df["road_id"].astype(str) == road_id]
    s = sub[["timestamp", metric]].copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], errors="coerce")
    s = s.dropna().sort_values("timestamp")
    if s.empty:
        return pd.DataFrame(columns=["timestamp", metric])
    if freq == "30-min":
        return s.groupby("timestamp")[metric].mean().reset_index()
    rule = "h" if freq == "Hourly" else "D"
    return (s.set_index("timestamp")[metric].resample(rule).mean()
            .dropna().reset_index())


def _label(metric: str) -> str:
    return "Traffic volume" if metric == "traffic_volume" else "Average speed"
