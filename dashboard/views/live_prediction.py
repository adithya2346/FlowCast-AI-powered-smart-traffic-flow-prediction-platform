"""FlowCast dashboard - Live Prediction view (Phase 14).

VIEW 1 - shows, for one road segment at its latest *observed* state (historical
dataset), the model's current-window prediction and the 30/60/90/120-minute
forecasts: traffic volume, average speed, congestion, estimated travel time,
accident-risk probability and prediction confidence.

Observed values and model predictions are labelled separately and never mixed.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards, status
from dashboard.utils import data, figures, theme


def render() -> None:
    """Render the Live Prediction view."""
    cards.section("Live prediction", "Latest observed state + model forecast (historical-data based).")

    try:
        roads = data.road_options()
        service = data.service()
    except Exception as exc:
        cards.notice(f"Prediction engine unavailable: {exc}")
        return

    names = data.road_names()
    horizons = list(data.prediction_manifest().get("horizons", [30, 60, 90, 120]))

    left, mid = st.columns([2, 1])
    with left:
        road_id = st.selectbox(
            "Road segment", roads,
            format_func=lambda r: f"{r} - {names.get(str(r), r)}",
            key="live_road",
        )
    with mid:
        horizon = st.selectbox("Forecast horizon", horizons, index=horizons.index(60)
                               if 60 in horizons else 0, format_func=lambda h: f"+{h} min",
                               key="live_horizon")

    try:
        result = service.predict(road_id, horizon=horizon)
    except Exception as exc:
        cards.notice(f"Could not predict for {road_id}: {exc}")
        return

    status.record_prediction(result)
    observed = result.get("observed", {})
    current = result["current"]
    forecast = result["horizons"][str(horizon)]

    # --- observed ---------------------------------------------------------
    cards.section("Observed state", f"Most recent dataset record: {_ts(observed.get('timestamp'))}")
    cards.kpi_row([
        {"label": "Traffic volume", "value": observed.get("traffic_volume"), "unit": "veh/30m"},
        {"label": "Average speed", "value": observed.get("avg_speed"), "unit": "km/h"},
        {"label": "Occupancy", "value": observed.get("occupancy"), "unit": "%"},
        {"label": "Travel time", "value": observed.get("travel_time"), "unit": "min"},
    ])
    cards.kpi_row([
        {"label": "Congestion (observed)", "value": observed.get("congestion_level")},
        {"label": "Weather", "value": observed.get("weather_condition")},
        {"label": "Rainfall", "value": observed.get("rainfall"), "unit": "mm"},
        {"label": "Segment length", "value": result.get("segment_length_km"), "unit": "km"},
    ])

    # --- current prediction ----------------------------------------------
    cards.section("Model output - current window")
    cards.kpi_row([
        {"label": "Predicted volume", "value": current.get("traffic_volume"), "unit": "veh/30m",
         "delta": f"confidence {_pct(current.get('traffic_volume_confidence'))}"},
        {"label": "Predicted speed", "value": current.get("avg_speed"), "unit": "km/h",
         "delta": f"confidence {_pct(current.get('avg_speed_confidence'))}"},
        {"label": "Predicted congestion", "value": current.get("congestion_label"),
         "delta": f"confidence {_pct(current.get('congestion_confidence'))}"},
        {"label": "Estimated travel time", "value": current.get("travel_time_min"), "unit": "min"},
    ])
    risk = current.get("accident_risk_probability")
    cards.kpi_row([
        {"label": "Accident-risk probability", "value": risk,
         "delta": "flagged" if current.get("accident_risk_flag") else "not flagged",
         "delta_color": theme.DANGER if current.get("accident_risk_flag") else theme.SUCCESS},
        {"label": "Accident-risk confidence", "value": current.get("accident_risk_confidence")},
    ])

    # --- selected horizon -------------------------------------------------
    cards.section(f"Forecast - +{horizon} minutes")
    cards.kpi_row([
        {"label": "Forecast volume", "value": forecast.get("traffic_volume"), "unit": "veh/30m",
         "delta": f"confidence {_pct(forecast.get('traffic_volume_confidence'))}"},
        {"label": "Forecast speed", "value": forecast.get("avg_speed"), "unit": "km/h",
         "delta": f"confidence {_pct(forecast.get('avg_speed_confidence'))}"},
        {"label": "Forecast congestion", "value": forecast.get("congestion_label"),
         "delta": "derived from predicted speed"},
        {"label": "Forecast travel time", "value": forecast.get("travel_time_min"), "unit": "min"},
    ])

    # --- charts -----------------------------------------------------------
    manifest = data.prediction_manifest()
    minutes = result["horizon_order"]
    vol_series = [result["horizons"][str(h)]["traffic_volume"] for h in minutes]
    spd_series = [result["horizons"][str(h)]["avg_speed"] for h in minutes]
    vol_band = _band(vol_series, minutes, manifest, "traffic_volume")
    spd_band = _band(spd_series, minutes, manifest, "avg_speed")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            figures.forecast_fan(minutes, vol_series, lower=vol_band[0], upper=vol_band[1],
                                 title="Volume forecast", y_title="veh / 30 min"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            figures.forecast_fan(minutes, spd_series, lower=spd_band[0], upper=spd_band[1],
                                 title="Speed forecast", y_title="km/h"),
            use_container_width=True,
        )

    proba = current.get("congestion_probabilities") or {}
    if proba:
        share = pd.DataFrame({"congestion_level": list(proba), "share": list(proba.values())})
        c3, c4 = st.columns([1, 1])
        with c3:
            st.plotly_chart(figures.congestion_share_bar(share, title="Current congestion probabilities"),
                            use_container_width=True)
        with c4:
            recent = data.timeline(road_id=road_id).tail(96)
            st.plotly_chart(figures.volume_timeline(recent, title="Recent observed volume"),
                            use_container_width=True)

    with st.expander("All horizons (table)"):
        st.dataframe(_horizon_table(result), use_container_width=True, hide_index=True)

    cards.notice(
        "Forecast values are model outputs from the historical dataset; the "
        "congestion class for future horizons is derived from the predicted speed "
        "because the dataset contains no future congestion labels.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _horizon_table(result: dict) -> pd.DataFrame:
    rows = []
    current = result["current"]
    rows.append({
        "horizon": "now", "traffic_volume": round(current["traffic_volume"], 1),
        "avg_speed": round(current["avg_speed"], 2), "congestion": current["congestion_label"],
        "travel_time_min": _round(current["travel_time_min"]),
    })
    for h in result["horizon_order"]:
        f = result["horizons"][str(h)]
        rows.append({
            "horizon": f"+{h}m", "traffic_volume": round(f["traffic_volume"], 1),
            "avg_speed": round(f["avg_speed"], 2), "congestion": f["congestion_label"],
            "travel_time_min": _round(f["travel_time_min"]),
        })
    return pd.DataFrame(rows)


def _band(values, minutes, manifest, metric):
    """Lower/upper bounds from the per-horizon validation residual std."""
    z = manifest.get("confidence", {}).get("z", 1.6449)
    lower, upper = [], []
    for value, h in zip(values, minutes):
        sigma = (manifest.get("horizon_models", {}).get(f"{metric}_{h}min", {}) or {}).get("sigma") or 0.0
        half = z * float(sigma)
        lower.append(value - half)
        upper.append(value + half)
    return lower, upper


def _pct(value: Optional[float]) -> str:
    return "--" if value is None else f"{float(value) * 100:.0f}%"


def _round(value) -> Optional[float]:
    return None if value is None else round(float(value), 2)


def _ts(value) -> str:
    return "--" if value is None else str(value)[:16].replace("T", " ")
