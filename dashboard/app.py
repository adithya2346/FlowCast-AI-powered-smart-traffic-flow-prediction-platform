"""FlowCast - Streamlit dashboard entry point (Phase 13).

Run from the project root::

    .venv\\Scripts\\streamlit.exe run dashboard/app.py

The app wires together the dark FlowCast theme, the sidebar navigation, the
data/model status strip and the individual dashboard views. It only ever reads
the persisted Phase 5-12 artefacts (dataset, models, manifests) through
:mod:`dashboard.utils.data`; it never retrains a model or fabricates traffic.

Important: FlowCast predictions are computed from the **historical** dataset.
No live traffic feed is integrated and none is implied.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# --- make the project importable regardless of how Streamlit is launched ---
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components import sidebar  # noqa: E402
from dashboard.utils import theme  # noqa: E402
from dashboard.views import NAV, load_view  # noqa: E402


def _page_config() -> None:
    st.set_page_config(
        page_title="FLOWCAST - Smart Traffic Management",
        page_icon="FC",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _header() -> None:
    """Render the main-page wordmark and subtitle."""
    st.markdown(
        """
        <div class="fc-brand" style="margin-bottom:14px">
            <div class="fc-logo">FC</div>
            <div>
                <div class="fc-title" style="font-size:34px">FLOW<span class="accent">CAST</span></div>
                <div class="fc-subtitle">AI-Powered Smart Traffic Management System</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Compose theme, navigation and the selected view."""
    _page_config()
    theme.register_plotly_template()
    theme.inject_theme()

    # Sidebar: only offer views whose module is importable in this installation.
    sidebar.render_brand()
    available = [opt for opt in NAV if load_view(opt["key"]) is not None]
    if not available:  # pragma: no cover - defensive
        st.error("No dashboard views are available.")
        return
    selected = sidebar.navigation(available)
    sidebar.footer()

    _header()

    module = load_view(selected)
    if module is None or not hasattr(module, "render"):  # pragma: no cover - defensive
        st.error(f"View '{selected}' is not available.")
        return
    try:
        module.render()
    except Exception as exc:  # keep the app usable and surface the real error
        st.error(f"This view could not be rendered: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)


if __name__ == "__main__":
    main()
