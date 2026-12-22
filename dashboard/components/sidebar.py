"""FlowCast dashboard - sidebar branding and navigation (Phase 13)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import streamlit as st

from dashboard.utils import theme


def render_brand() -> None:
    """Render the FlowCast logo/wordmark at the top of the sidebar."""
    st.sidebar.markdown(
        """
        <div class="fc-brand">
            <div class="fc-logo">FC</div>
            <div>
                <div class="fc-title">FLOW<span class="accent">CAST</span></div>
                <div class="fc-subtitle">Smart Traffic Management</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def navigation(options: Sequence[Dict[str, str]], *, key: str = "flowcast_nav") -> str:
    """Render the sidebar menu and return the selected view key.

    ``options`` is an ordered sequence of ``{"key", "title", "group"}`` mappings.
    Options stay grouped in their declared order; the selected view's ``key`` is
    returned.
    """
    titles: List[str] = []
    by_title: Dict[str, str] = {}
    for opt in options:
        label = f"{opt['title']}"
        if label in by_title:  # keep labels unique
            label = f"{label} ({opt['key']})"
        titles.append(label)
        by_title[label] = opt["key"]

    groups = _group_order(options)
    st.sidebar.markdown(
        f'<div class="fc-caption">NAVIGATION &middot; {len(titles)} views</div>',
        unsafe_allow_html=True,
    )
    chosen = st.sidebar.radio("Navigate", options=titles, key=key, label_visibility="collapsed")
    if groups:
        st.sidebar.caption("Sections: " + " / ".join(groups))
    return by_title[chosen]


def _group_order(options: Sequence[Dict[str, str]]) -> List[str]:
    """Ordered, de-duplicated group names."""
    seen: List[str] = []
    for opt in options:
        group = opt.get("group", "Views")
        if group not in seen:
            seen.append(group)
    return seen


def footer() -> None:
    """Render the sidebar footer with the project identity."""
    st.sidebar.markdown(
        '<div class="fc-caption" style="margin-top:18px">'
        "FlowCast - AI-Powered Smart Traffic Flow Prediction Platform<br>"
        "Historical-data decision support. Not a live traffic feed."
        "</div>",
        unsafe_allow_html=True,
    )
