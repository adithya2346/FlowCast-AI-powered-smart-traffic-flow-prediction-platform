"""FlowCast dashboard - dark theme, palette and shared Plotly styling.

Phase 13. All colours and the Plotly template live here so every view renders a
consistent, professional traffic-command-centre look. Nothing in this module
touches the data or the models.
"""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BACKGROUND: str = "#0b0f17"
PANEL: str = "#141a24"
PANEL_ALT: str = "#1b2230"
BORDER: str = "#26303f"
TEXT: str = "#e6edf3"
TEXT_MUTED: str = "#8b98a9"
ACCENT: str = "#22d3ee"          # cyan - FlowCast signature
ACCENT_SOFT: str = "#0ea5b7"
SUCCESS: str = "#2ecc71"
WARNING: str = "#f1c40f"
DANGER: str = "#e74c3c"
INFO: str = "#4c9aff"

# Congestion-severity colour scale (Free-flow -> Severe).
CONGESTION_COLORS: Dict[str, str] = {
    "Free-flow": "#2ecc71",
    "Moderate": "#f1c40f",
    "Heavy": "#e67e22",
    "Severe": "#e74c3c",
}

# Ordered congestion levels used across the dashboard.
CONGESTION_ORDER = ("Free-flow", "Moderate", "Heavy", "Severe")

# Default categorical colour sequence for multi-series charts.
CATEGORICAL: tuple = (
    ACCENT, "#f59e0b", "#a78bfa", "#34d399", "#f472b6",
    "#60a5fa", "#facc15", "#fb923c", "#4ade80", "#e879f9",
)


def congestion_color(label: str) -> str:
    """Return the palette colour for a congestion label (falls back to accent)."""
    return CONGESTION_COLORS.get(str(label), ACCENT)


# ---------------------------------------------------------------------------
# Plotly template
# ---------------------------------------------------------------------------
def register_plotly_template() -> str:
    """Register and activate the ``flowcast`` Plotly template.

    Returns the template name so callers can pass ``template=...`` explicitly.
    """
    pio.templates["flowcast"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=PANEL,
            plot_bgcolor=PANEL,
            font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=13),
            colorway=list(CATEGORICAL),
            title=dict(font=dict(size=16, color=TEXT), x=0.01, xanchor="left"),
            margin=dict(l=50, r=24, t=52, b=44),
            legend=dict(
                bgcolor="rgba(0,0,0,0)", bordercolor=BORDER,
                font=dict(color=TEXT_MUTED),
            ),
            xaxis=dict(
                gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER,
                tickfont=dict(color=TEXT_MUTED), title=dict(font=dict(color=TEXT_MUTED)),
            ),
            yaxis=dict(
                gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER,
                tickfont=dict(color=TEXT_MUTED), title=dict(font=dict(color=TEXT_MUTED)),
            ),
            hoverlabel=dict(bgcolor=PANEL_ALT, font=dict(color=TEXT)),
        )
    )
    pio.templates.default = "flowcast"
    return "flowcast"


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
_CSS = f"""
<style>
    .stApp {{
        background: radial-gradient(circle at 12% -10%, #12202e 0%, {BACKGROUND} 46%);
        color: {TEXT};
    }}
    section[data-testid="stSidebar"] {{
        background: {PANEL};
        border-right: 1px solid {BORDER};
    }}
    section[data-testid="stSidebar"] * {{ color: {TEXT}; }}
    h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: 0.2px; }}
    .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }}

    /* Branding block */
    .fc-brand {{ display: flex; align-items: center; gap: 16px; margin-bottom: 4px; }}
    .fc-logo {{
        width: 54px; height: 54px; border-radius: 14px; flex: 0 0 auto;
        background: linear-gradient(140deg, {ACCENT} 0%, {ACCENT_SOFT} 100%);
        display: flex; align-items: center; justify-content: center;
        font-size: 26px; font-weight: 800; color: {BACKGROUND};
        box-shadow: 0 6px 22px rgba(34, 211, 238, 0.28);
    }}
    .fc-title {{ font-size: 30px; font-weight: 800; line-height: 1.05; color: {TEXT}; }}
    .fc-title .accent {{ color: {ACCENT}; }}
    .fc-subtitle {{
        font-size: 13px; letter-spacing: 3px; text-transform: uppercase;
        color: {TEXT_MUTED}; font-weight: 600;
    }}

    /* KPI cards */
    .fc-kpi {{
        background: linear-gradient(160deg, {PANEL_ALT} 0%, {PANEL} 100%);
        border: 1px solid {BORDER}; border-radius: 14px;
        padding: 16px 18px; height: 100%;
    }}
    .fc-kpi .label {{
        font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px;
        color: {TEXT_MUTED}; font-weight: 600;
    }}
    .fc-kpi .value {{ font-size: 27px; font-weight: 800; color: {TEXT}; margin-top: 6px; }}
    .fc-kpi .unit {{ font-size: 14px; color: {TEXT_MUTED}; font-weight: 600; margin-left: 4px; }}
    .fc-kpi .delta {{ font-size: 12px; margin-top: 6px; color: {TEXT_MUTED}; }}

    /* Generic panels */
    .fc-panel {{
        background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 18px 20px; margin-bottom: 8px;
    }}
    .fc-panel h4 {{ margin: 0 0 10px 0; font-size: 15px; color: {TEXT}; }}

    /* Status pills */
    .fc-pill {{
        display: inline-flex; align-items: center; gap: 8px;
        padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
        border: 1px solid {BORDER}; background: {PANEL_ALT}; color: {TEXT};
        margin: 0 8px 8px 0;
    }}
    .fc-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
    .fc-ok {{ color: {SUCCESS}; }}
    .fc-warn {{ color: {WARNING}; }}
    .fc-err {{ color: {DANGER}; }}

    /* Section heading */
    .fc-section {{
        font-size: 18px; font-weight: 700; color: {TEXT};
        margin: 6px 0 2px 0; padding-left: 12px;
        border-left: 4px solid {ACCENT};
    }}
    .fc-caption {{ color: {TEXT_MUTED}; font-size: 12.5px; margin-bottom: 12px; }}

    /* Notice / disclaimer */
    .fc-notice {{
        background: {PANEL_ALT}; border: 1px solid {BORDER}; border-left: 4px solid {WARNING};
        border-radius: 10px; padding: 12px 16px; color: {TEXT_MUTED}; font-size: 13px;
    }}
    .fc-notice.accent {{ border-left-color: {ACCENT}; }}

    /* DataFrame tweaks */
    [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}

    /* Navigation radio as a menu */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        padding: 7px 10px; border-radius: 9px; width: 100%;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background: {PANEL_ALT};
    }}
</style>
"""


def inject_theme() -> None:
    """Inject the FlowCast dark-theme CSS into the current Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi_card_html(label: str, value: str, *, unit: str = "", delta: str = "",
                  delta_color: str = TEXT_MUTED) -> str:
    """Return the HTML for one KPI card (used by ``dashboard.components.cards``)."""
    unit_html = f'<span class="unit">{unit}</span>' if unit else ""
    delta_html = (
        f'<div class="delta" style="color:{delta_color}">{delta}</div>' if delta else ""
    )
    return (
        f'<div class="fc-kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}{unit_html}</div>{delta_html}</div>'
    )


def pill_html(label: str, *, color: str = SUCCESS) -> str:
    """Return the HTML for one status pill."""
    return (
        f'<span class="fc-pill"><span class="fc-dot" style="background:{color}"></span>'
        f"{label}</span>"
    )
