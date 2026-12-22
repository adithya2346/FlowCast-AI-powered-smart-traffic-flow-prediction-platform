"""FlowCast dashboard - status strips, disclaimer and last-prediction summary.

Phase 13. These helpers read the *real* dataset/model metadata (via
:mod:`dashboard.utils.data`) and surface it as status pills and KPI cards so the
operator can always see what data and which models back the current page.
"""

from __future__ import annotations

from typing import Dict, Optional

import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, theme

_LAST_PREDICTION_KEY = "flowcast_last_prediction"


# ---------------------------------------------------------------------------
# Session state (last prediction)
# ---------------------------------------------------------------------------
def _state():
    """Return Streamlit session state, or ``None`` outside a Streamlit runtime."""
    try:
        return st.session_state
    except Exception:  # pragma: no cover - only outside a Streamlit run
        return None


def record_prediction(result: Dict) -> None:
    """Store the most recent prediction result for the status strip."""
    state = _state()
    if state is None:
        return
    current = result.get("current", {})
    state[_LAST_PREDICTION_KEY] = {
        "road_id": result.get("road_id"),
        "timestamp": result.get("timestamp"),
        "volume": current.get("traffic_volume"),
        "speed": current.get("avg_speed"),
        "congestion": current.get("congestion_label"),
        "horizons": result.get("horizon_order", []),
    }


def last_prediction() -> Optional[Dict]:
    """Return the last stored prediction summary (or ``None``)."""
    state = _state()
    return None if state is None else state.get(_LAST_PREDICTION_KEY)


# ---------------------------------------------------------------------------
# Data status
# ---------------------------------------------------------------------------
def data_status_strip() -> Optional[dict]:
    """Render a compact dataset-status strip. Returns the status dict (or None)."""
    cards.section("Data status")
    try:
        status = data.dataset_status()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return None

    cards.kpi_row([
        {"label": "Records", "value": status["n_records"]},
        {"label": "Road segments", "value": status["n_segments"]},
        {"label": "Model features", "value": status["n_features"]},
        {"label": "Missing cells", "value": status["missing_pct"], "unit": "%"},
    ])
    cards.caption(
        f"Source: {status['path']}  |  Coverage: "
        f"{_short(status['start'])} to {_short(status['end'])}  |  "
        f"{status['n_columns']} columns"
    )
    cards.pill_row([
        ("Historical dataset loaded", theme.SUCCESS),
        ("No live traffic feed", theme.WARNING),
    ])
    return status


# ---------------------------------------------------------------------------
# Model status
# ---------------------------------------------------------------------------
def model_status_strip() -> Optional[dict]:
    """Render a compact model-status strip. Returns the status dict (or None)."""
    cards.section("Model status")
    try:
        status = data.model_status()
    except Exception as exc:
        cards.notice(f"Models unavailable: {exc}")
        return None

    horizons = status.get("horizons") or []
    cards.kpi_row([
        {"label": "Forecast horizons", "value": len(horizons),
         "delta": " / ".join(f"{h}m" for h in horizons)},
        {"label": "Current models", "value": len(status.get("current_models") or [])},
        {"label": "Horizon models", "value": len(status.get("horizon_models") or [])},
        {"label": "Segments", "value": status.get("n_segments")},
    ])
    roc = status.get("accident_roc_auc")
    pills = [
        ("Models loaded", theme.SUCCESS),
        ("Accident risk: " + ("ROC-AUC %.3f" % roc if isinstance(roc, (int, float)) else "n/a"),
         theme.WARNING if not isinstance(roc, (int, float)) or roc < 0.7 else theme.SUCCESS),
        ("Built " + _short(status.get("generated_at")), theme.ACCENT),
    ]
    cards.pill_row(pills)
    return status


# ---------------------------------------------------------------------------
# Disclaimer + last prediction
# ---------------------------------------------------------------------------
def disclaimer() -> None:
    """Render the mandatory historical-data / no-live-feed disclaimer."""
    cards.notice(
        "All predictions on this platform are generated from the <b>historical "
        "FlowCast dataset</b> and the trained models. They are <b>not</b> derived "
        "from a live traffic feed; no real-time sensor or public traffic API is "
        "integrated.",
    )


def last_prediction_info() -> None:
    """Render the last-prediction information line (Phase 13 requirement)."""
    last = last_prediction()
    cards.section("Last prediction")
    if not last:
        cards.notice("No prediction has been run in this session yet.", accent=True)
        return
    cards.pill_row([
        (f"Road {last.get('road_id')}", theme.ACCENT),
        (f"Observed state {_short(last.get('timestamp'))}", theme.INFO),
        (f"Volume {cards._fmt(last.get('volume'))}", theme.SUCCESS),
        (f"Speed {cards._fmt(last.get('speed'))} km/h", theme.INFO),
        (f"Congestion {last.get('congestion')}", theme.WARNING),
        ("Horizons " + "/".join(f"{h}m" for h in last.get("horizons", [])), theme.TEXT_MUTED),
    ])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _short(value) -> str:
    """Shorten an ISO timestamp for display."""
    if value is None:
        return "--"
    text = str(value)
    return text[:16].replace("T", " ") if len(text) > 16 else text
