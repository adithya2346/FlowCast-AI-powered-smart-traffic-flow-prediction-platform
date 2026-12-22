"""FlowCast dashboard utility helpers (Phase 13).

Pure, Streamlit-light helpers shared by every dashboard view:

* :mod:`dashboard.utils.theme` - dark theme palette, CSS injection and the
  shared Plotly template.
* :mod:`dashboard.utils.data` - cached, read-only access to the engineered
  feature dataset, the trained models and the prediction engine.
* :mod:`dashboard.utils.figures` - Plotly figure builders (historical,
  comparison, heatmap, forecast, model-performance and weather charts).

Keeping the plotting and data logic here (instead of inline in the views) makes
the dashboard behaviour unit-testable without a running Streamlit server.
"""
