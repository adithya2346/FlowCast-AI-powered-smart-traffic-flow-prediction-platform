"""FlowCast dashboard - view registry (Phase 13).

The dashboard is organised as a set of independent view modules, each exposing a
``render()`` function. :data:`NAV` declares the sidebar order and grouping;
:func:`load_view` imports a view module on demand so a partially-installed app
(the foundation phase) still runs: any view whose module is not yet present is
simply skipped by the router.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Dict, List, Optional, Tuple

# Ordered navigation definition: key -> view module ``dashboard.views.<key>``.
NAV: Tuple[Dict[str, str], ...] = (
    {"key": "overview", "title": "Overview", "group": "Overview"},
    {"key": "live_prediction", "title": "Live Prediction", "group": "Prediction"},
    {"key": "forecast", "title": "Forecast Visualization", "group": "Prediction"},
    {"key": "confidence", "title": "Prediction Confidence", "group": "Prediction"},
    {"key": "historical_trends", "title": "Historical Trends", "group": "Analytics"},
    {"key": "congestion_heatmap", "title": "Congestion Heatmap", "group": "Analytics"},
    {"key": "road_comparison", "title": "Road Comparison", "group": "Analytics"},
    {"key": "weather", "title": "Weather vs Traffic", "group": "Analytics"},
    {"key": "model_performance", "title": "Model Performance", "group": "Models"},
    {"key": "feature_importance", "title": "Feature Importance", "group": "Models"},
    {"key": "data_modules", "title": "Data & Reports", "group": "Data"},
)

#: Documented set of the nine required dashboard views (PRD section 14).
REQUIRED_VIEWS: Tuple[str, ...] = (
    "live_prediction", "historical_trends", "congestion_heatmap", "road_comparison",
    "model_performance", "feature_importance", "forecast", "confidence", "weather",
)


def load_view(key: str) -> Optional[ModuleType]:
    """Import ``dashboard.views.<key>`` and return the module, or ``None``."""
    try:
        return importlib.import_module(f"dashboard.views.{key}")
    except ModuleNotFoundError:
        return None


def registered_keys() -> List[str]:
    """Keys whose view module is importable in the current installation."""
    return [opt["key"] for opt in NAV if load_view(opt["key"]) is not None]
