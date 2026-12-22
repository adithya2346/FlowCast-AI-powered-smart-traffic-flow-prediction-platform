"""FlowCast dashboard - cards, headings and status pills (Phase 13)."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import streamlit as st

from dashboard.utils import theme


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
def kpi(label: str, value, *, unit: str = "", delta: str = "",
        delta_color: str = theme.TEXT_MUTED) -> None:
    """Render one KPI card."""
    st.markdown(
        theme.kpi_card_html(label, _fmt(value), unit=unit, delta=delta, delta_color=delta_color),
        unsafe_allow_html=True,
    )


def kpi_row(items: Sequence[dict], *, per_row: int = 4) -> None:
    """Render KPI cards in a responsive grid.

    Each item is a mapping with keys ``label``, ``value`` and optional ``unit``,
    ``delta``, ``delta_color``.
    """
    items = list(items)
    for start in range(0, len(items), per_row):
        chunk = items[start:start + per_row]
        cols = st.columns(len(chunk))
        for col, item in zip(cols, chunk):
            with col:
                kpi(
                    item["label"], item.get("value"),
                    unit=item.get("unit", ""), delta=item.get("delta", ""),
                    delta_color=item.get("delta_color", theme.TEXT_MUTED),
                )


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def section(title: str, caption: str = "") -> None:
    """Render a section heading with an optional caption."""
    st.markdown(f'<div class="fc-section">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="fc-caption">{caption}</div>', unsafe_allow_html=True)


def panel(title: str) -> None:
    """Render a small titled panel header."""
    st.markdown(f'<div class="fc-panel"><h4>{title}</h4></div>', unsafe_allow_html=True)


def notice(text: str, *, accent: bool = False) -> None:
    """Render a muted notice / disclaimer box."""
    cls = "fc-notice accent" if accent else "fc-notice"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def pill(label: str, *, color: str = theme.SUCCESS) -> None:
    """Render a single status pill."""
    st.markdown(theme.pill_html(label, color=color), unsafe_allow_html=True)


def pill_row(items: Iterable[Tuple[str, str]]) -> None:
    """Render several pills in a row. Each item is ``(label, color)``."""
    html = "".join(theme.pill_html(label, color=color) for label, color in items)
    st.markdown(f'<div style="margin-bottom:6px">{html}</div>', unsafe_allow_html=True)


def caption(text: str) -> None:
    """Render a muted caption line."""
    st.markdown(f'<div class="fc-caption">{text}</div>', unsafe_allow_html=True)


def _fmt(value) -> str:
    """Format a KPI value compactly (thousands separators, no trailing zeros)."""
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 100:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:,.1f}"
        return f"{value:.3f}"
    return str(value)


def metric_delta(value: Optional[float], *, suffix: str = "", higher_is_better: bool = True) -> Tuple[str, str]:
    """Return ``(text, color)`` for a delta string given a signed value."""
    if value is None:
        return "", theme.TEXT_MUTED
    arrow = "+" if value >= 0 else ""
    good = (value >= 0) == higher_is_better
    color = theme.SUCCESS if good else theme.DANGER
    return f"{arrow}{value:.3f}{suffix}", color
