"""FlowCast dashboard - Weather vs Traffic view (Phase 9 / VIEW 9, Phase 17).

VIEW 9 - relationships between weather and traffic in the *observed* historical
dataset: weather conditions, rainfall, temperature and visibility against traffic
volume, average speed and congestion. Purely descriptive analytics on real
observations - no model output and no live feed.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures, theme

_METRICS = {
    "traffic_volume": "Traffic volume (veh/30m)",
    "avg_speed": "Average speed (km/h)",
    "occupancy": "Occupancy (%)",
}
_WEATHER_VARS = ("temperature", "rainfall", "visibility")


def render() -> None:
    """Render the Weather vs Traffic view."""
    cards.section("Weather vs traffic",
                  "Observed weather conditions against traffic volume, speed and congestion.")

    try:
        df = data.features()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return

    obs = _observed_weather(df)
    if obs.empty:
        cards.notice("No observed weather/traffic records available.")
        return

    names = data.road_names()
    roads = ["All segments"] + data.road_options()
    left, mid = st.columns([2, 2])
    with left:
        road = st.selectbox("Road segment", roads,
                            format_func=lambda r: r if r == "All segments" else f"{r} - {names.get(str(r), r)}",
                            key="wx_road")
    with mid:
        metric = st.selectbox("Traffic metric", list(_METRICS),
                              format_func=lambda m: _METRICS[m], key="wx_metric")

    if road != "All segments":
        obs = obs[obs["road_id"].astype(str) == str(road)]
    if obs.empty:
        cards.notice("No records for the selected segment.")
        return

    _summary(obs)
    _by_condition(obs, metric)
    _weather_variables(obs, metric)
    _congestion_relationship(obs)

    cards.notice(
        "Weather variables are observed historical values joined to each 30-minute "
        "window; these are descriptive relationships, not causal effects, and the "
        "dataset covers January-May only.",
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _summary(obs: pd.DataFrame) -> None:
    cards.section("Observed weather summary")
    cards.kpi_row([
        {"label": "Wet windows", "value": _pct(_share(obs["rainfall"] > 0))},
        {"label": "Mean rainfall", "value": _mean(obs["rainfall"]), "unit": "mm"},
        {"label": "Mean temperature", "value": _mean(obs["temperature"]), "unit": "C"},
        {"label": "Mean visibility", "value": _mean(obs["visibility"]), "unit": "km"},
    ])
    if "weather_condition" in obs.columns:
        counts = obs["weather_condition"].value_counts().rename_axis("weather_condition").reset_index(name="count")
        st.dataframe(counts, use_container_width=True, hide_index=True)


def _by_condition(obs: pd.DataFrame, metric: str) -> None:
    if "weather_condition" not in obs.columns or metric not in obs.columns:
        return
    cards.section("Traffic by weather condition")
    data_box = obs[["weather_condition", metric]].dropna()
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(figures.weather_box(data_box, category="weather_condition", metric=metric,
                                            title=f"{_METRICS.get(metric, metric)} by condition"),
                        use_container_width=True)
    with c2:
        means = (data_box.groupby("weather_condition")[metric].mean()
                 .rename("value").reset_index())
        st.plotly_chart(figures.profile_bar(means, x="weather_condition", y="value",
                                            title="Mean by condition", y_title=metric),
                        use_container_width=True)


def _weather_variables(obs: pd.DataFrame, metric: str) -> None:
    if metric not in obs.columns:
        return
    cards.section("Weather variables vs traffic",
                  "Each panel plots one weather variable against the selected traffic metric.")
    cols = st.columns(len(_WEATHER_VARS))
    for col, var in zip(cols, _WEATHER_VARS):
        if var not in obs.columns:
            continue
        with col:
            scatter = obs[[var, metric]].dropna()
            scatter = scatter.sample(min(len(scatter), 4000), random_state=42) if len(scatter) > 4000 else scatter
            corr = scatter[var].corr(scatter[metric]) if len(scatter) > 2 else None
            st.plotly_chart(figures.weather_scatter(scatter, x=var, y=metric,
                                                    title=f"{var} vs {metric} (r={_r(corr)})"),
                            use_container_width=True)


def _congestion_relationship(obs: pd.DataFrame) -> None:
    if "weather_condition" not in obs.columns or "congestion_level" not in obs.columns:
        return
    cards.section("Congestion mix by weather condition",
                  "Share of observed windows at each congestion level, within each weather condition.")
    share = data.congestion_share(obs, by="weather_condition")
    if share.empty:
        return
    pivot = (share.pivot(index="weather_condition", columns="congestion_level", values="share")
             .reindex(columns=[c for c in theme.CONGESTION_ORDER if c in share["congestion_level"].unique()])
             .reset_index())
    st.dataframe(pivot, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _observed_weather(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["road_id", "weather_condition", "temperature", "rainfall", "visibility",
            "traffic_volume", "avg_speed", "occupancy", "congestion_level"]
    present = [c for c in cols if c in df.columns]
    if "weather_condition" not in present:
        return df.iloc[0:0]
    return df[df["weather_condition"].notna()][present]


def _share(mask: pd.Series) -> Optional[float]:
    mask = mask.dropna()
    return None if mask.empty else float(mask.mean())


def _mean(series) -> Optional[float]:
    if series is None:
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else round(float(values.mean()), 2)


def _pct(value: Optional[float]) -> str:
    return "--" if value is None else f"{value * 100:.0f}%"


def _r(value) -> str:
    return "--" if value is None or pd.isna(value) else f"{float(value):.2f}"
