"""FlowCast Streamlit dashboard package (Phase 13).

Run the dashboard from the project root with::

    .venv\\Scripts\\streamlit.exe run dashboard/app.py

Package layout
--------------
* :mod:`dashboard.app` - entry point: branding, sidebar navigation, status
  strip and the router that dispatches to each view.
* :mod:`dashboard.components` - reusable UI building blocks (KPI cards, section
  headings, status pills, sidebar).
* :mod:`dashboard.utils` - theme, read-only data/model access, Plotly figure
  builders and export helpers.
* :mod:`dashboard.views` - the individual dashboard views.
"""
