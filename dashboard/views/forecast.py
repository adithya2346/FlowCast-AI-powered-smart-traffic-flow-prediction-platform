"""FlowCast dashboard - Forecast Visualization view (Phase 17).

VIEW 7 - dedicated multi-horizon forecast page: the 30/60/90/120-minute traffic
volume and average-speed forecasts, the observed-versus-predicted volume at the
forecast origin, and the forecast congestion class per horizon (derived from the
predicted speed). Values are model outputs from the historical dataset.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards, status
from dashboard.utils import data, figures, theme


def render() -> None:
    """Render the Forecast Visualization view."""
    cards.section("Forecast visualization",
                  "30 / 60 / 90 / 120-minute forecasts for one road segment (historical-data based).")

    try:
        roads = data.road_options()
        service = data.service()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Prediction engine unavailable: {exc}")
        return

    names = data.road_names()
    road_id = st.selectbox("Road segment", roads,
                           format_func=lambda r: f"{r} - {names.get(str(r), r)}",
                           key="fc_road")
    try:
        result = service.predict(road_id)
    except Exception as exc:
        cards.notice(f"Could not forecast for {road_id}: {exc}")
        return
    status.record_prediction(result)

    minutes = result["horizon_order"]
    horizons = result["horizons"]
    observed = result.get("observed", {})

    frame = _horizon_frame(minutes, horizons)

    # --- horizon KPI grid -------------------------------------------------
    cards.section("Forecasts by horizon")
    for start in range(0, len(minutes), 4):
        chunk = minutes[start:start + 4]
        cols = st.columns(len(chunk))
        for col, h in zip(cols, chunk):
            f = horizons[str(h)]
            with col:
                cards.kpi(f"+{h} min volume", f["traffic_volume"], unit="veh/30m",
                          delta=f"conf {_pct(f.get('traffic_volume_confidence'))}")
                cards.kpi(f"+{h} min speed", f["avg_speed"], unit="km/h",
                          delta=f"conf {_pct(f.get('avg_speed_confidence'))}")
                cards.kpi(f"+{h} min congestion", f["congestion_label"],
                          delta="from predicted speed")

    # --- volume / speed fan ----------------------------------------------
    vol_band = _band([f["traffic_volume"] for f in (horizons[str(h)] for h in minutes)], minutes, manifest, "traffic_volume")
    spd_band = _band([f["avg_speed"] for f in (horizons[str(h)] for h in minutes)], minutes, manifest, "avg_speed")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            figures.forecast_fan(minutes, [horizons[str(h)]["traffic_volume"] for h in minutes],
                                 lower=vol_band[0], upper=vol_band[1],
                                 title="Traffic-volume forecast", y_title="veh / 30 min"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            figures.forecast_fan(minutes, [horizons[str(h)]["avg_speed"] for h in minutes],
                                 lower=spd_band[0], upper=spd_band[1],
                                 title="Average-speed forecast", y_title="km/h"),
            use_container_width=True,
        )

    # --- actual vs predicted ---------------------------------------------
    cards.section("Observed vs predicted traffic volume",
                  "Observed latest volume at the forecast origin compared with the model's horizon forecasts.")
    obs_vol = _num(observed.get("traffic_volume"))
    compare = pd.DataFrame({
        "point": ["observed now"] + [f"+{h}m" for h in minutes],
        "traffic_volume": ([obs_vol] if obs_vol is not None else []) +
                          [horizons[str(h)]["traffic_volume"] for h in minutes],
    })
    st.plotly_chart(figures.profile_bar(compare, x="point", y="traffic_volume",
                                        title="Observed now vs forecast volume", y_title="veh / 30 min"),
                    use_container_width=True)

    # --- forecast congestion ---------------------------------------------
    cards.section("Forecast congestion")
    cards.pill_row([
        (f"+{h}m: {horizons[str(h)]['congestion_label']}",
         theme.congestion_color(horizons[str(h)]["congestion_label"]))
        for h in minutes
    ])
    st.dataframe(frame, use_container_width=True, hide_index=True)

    cards.notice(
        "Forecasts are generated per horizon by horizon-specific regressors trained "
        "directly on the future targets. Future congestion has no labels in the "
        "dataset and is therefore derived from the predicted speed's nearest "
        "training class centre.",
    )
    cards.caption(
        f"Origin: {_ts(result.get('timestamp'))}  |  Segment length: "
        f"{result.get('segment_length_km')} km"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _horizon_frame(minutes: List[int], horizons: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for h in minutes:
        f = horizons[str(h)]
        rows.append({
            "horizon": f"+{h}m",
            "traffic_volume": round(f["traffic_volume"], 1),
            "avg_speed": round(f["avg_speed"], 2),
            "congestion": f["congestion_label"],
            "travel_time_min": None if f.get("travel_time_min") is None else round(f["travel_time_min"], 2),
            "volume_confidence": _pct(f.get("traffic_volume_confidence")),
            "speed_confidence": _pct(f.get("avg_speed_confidence")),
        })
    return pd.DataFrame(rows)


def _band(values, minutes, manifest, metric):
    z = manifest.get("confidence", {}).get("z", 1.6449)
    lower, upper = [], []
    for value, h in zip(values, minutes):
        sigma = (manifest.get("horizon_models", {}).get(f"{metric}_{h}min", {}) or {}).get("sigma") or 0.0
        half = z * float(sigma)
        lower.append(value - half)
        upper.append(value + half)
    return lower, upper


def _num(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pct(value: Optional[float]) -> str:
    return "--" if value is None else f"{float(value) * 100:.0f}%"


def _ts(value) -> str:
    return "--" if value is None else str(value)[:16].replace("T", " ")
