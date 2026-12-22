"""FlowCast dashboard - Overview view (Phase 13).

Landing page: project branding, data status, model status, last-prediction
information and a snapshot of the network drawn from the real persisted
artefacts (dataset summary and the Phase 9-12 manifests).
"""

from __future__ import annotations

import streamlit as st

from dashboard.components import cards, status
from dashboard.utils import data, theme


def render() -> None:
    """Render the Overview page."""
    st.markdown(
        '<div class="fc-title" style="font-size:26px">Network Overview</div>',
        unsafe_allow_html=True,
    )
    cards.caption(
        "FlowCast command center for the Northline corridor - 25 monitored road "
        "segments, 30-minute observation grain, four forecast horizons "
        "(30/60/90/120 min)."
    )
    status.disclaimer()

    # --- dataset + model status ------------------------------------------
    status.data_status_strip()
    status.model_status_strip()

    # --- network snapshot from real manifests -----------------------------
    cards.section("Prediction capability", "Derived from the Phase 12 engine manifest.")
    manifest = data.prediction_manifest()
    horizons = manifest.get("horizons", [])
    cards.kpi_row([
        {"label": "Forecast horizons", "value": "/".join(f"{h}m" for h in horizons) or "--"},
        {"label": "Congestion classes", "value": "4",
         "delta": "Free-flow / Moderate / Heavy / Severe"},
        {"label": "Speed->congestion acc.", "value": manifest.get("congestion", {}).get("derived_accuracy_test")},
        {"label": "Confidence interval", "value": manifest.get("confidence", {}).get("interval", "--")},
    ])

    # --- documented limitations -------------------------------------------
    limitations = data.engine_limitations()
    if limitations:
        cards.section("Known limitations")
        cards.notice("<br>".join(f"&bull; {t}" for t in limitations))

    # --- last prediction ---------------------------------------------------
    status.last_prediction_info()
