"""FlowCast dashboard - Feature Importance view (Phase 16).

VIEW 6 - explainability from the persisted Phase 8 optimisation run:
top-20 features, importance by prediction task, the tuned-family comparison for
the selected model, and honest explainability notes. Every ranking is read from
``models/optimized/manifest.json`` (built-in XGBoost gain and permutation
importance); nothing is fabricated here.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures

_TASKS = {
    "traffic_volume": "Traffic volume (regression)",
    "avg_speed": "Average speed (regression)",
    "congestion": "Congestion (classification)",
}

_KINDS = {
    "permutation": "Permutation (drop in validation score)",
    "builtin": "Built-in tree gain (XGBoost)",
}


def render() -> None:
    """Render the Feature Importance view."""
    cards.section("Feature importance", "Ranked drivers of each prediction task (Phase 8 optimisation).")

    try:
        manifest = data.optimized_manifest()
    except Exception as exc:
        cards.notice(f"Optimisation manifest unavailable: {exc}")
        return
    if not manifest:
        cards.notice("No optimisation manifest found (run the Phase 8 pipeline).")
        return

    task = st.selectbox("Prediction task", list(_TASKS),
                        format_func=lambda t: _TASKS[t], key="fi_task")
    kind = st.radio("Importance method", list(_KINDS),
                    format_func=lambda k: _KINDS[k], horizontal=True, key="fi_kind")

    ranked = data.feature_importance(task, kind=kind, top=20)
    if not ranked:
        cards.notice("No feature importance recorded for this task / method.")
        return

    _render_summary(task, kind, ranked)
    _render_ranking(ranked, kind)
    _render_by_task(kind)
    _render_model_comparison(task, manifest)
    _render_explainability(kind)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _render_summary(task: str, kind: str, ranked: List[Tuple[str, float]]) -> None:
    total = sum(abs(float(v)) for _, v in ranked)
    top_feature, top_value = ranked[0]
    cards.kpi_row([
        {"label": "Features ranked", "value": len(ranked)},
        {"label": "Top feature", "value": top_feature},
        {"label": "Top share", "value": _pct(abs(float(top_value)), total)},
        {"label": "Method", "value": _KINDS[kind].split(" (")[0]},
    ])


def _render_ranking(ranked: List[Tuple[str, float]], kind: str) -> None:
    cards.section("Top 20 features", _KINDS[kind])
    st.plotly_chart(
        figures.importance_bar(ranked, top=20, title="Top 20 features",
                               value_title="importance"),
        use_container_width=True,
    )
    total = sum(abs(float(v)) for _, v in ranked)
    table = pd.DataFrame([
        {"rank": i, "feature": name, "importance": float(value),
         "share_pct": round(abs(float(value)) / total * 100.0, 2) if total else None}
        for i, (name, value) in enumerate(ranked, start=1)
    ])
    st.dataframe(table, use_container_width=True, hide_index=True)


def _render_by_task(kind: str) -> None:
    cards.section("Importance by prediction task",
                  "Top 10 features for each task. Features near the top of every task are the "
                  "most transferable signals; task-specific names reflect that task's target.")
    cols = st.columns(len(_TASKS))
    ranks: Dict[str, List[str]] = {}
    for col, (task, label) in zip(cols, _TASKS.items()):
        ranked = data.feature_importance(task, kind=kind, top=10)
        ranks[task] = [name for name, _ in ranked]
        with col:
            cards.caption(label)
            if not ranked:
                cards.notice("n/a", accent=True)
                continue
            st.dataframe(
                pd.DataFrame([{"feature": n, "importance": round(float(v), 4)}
                              for n, v in ranked]),
                use_container_width=True, hide_index=True,
            )

    common = set.intersection(*[set(v) for v in ranks.values()]) if ranks else set()
    if common:
        cards.pill_row([(name, "#22d3ee") for name in sorted(common)])
        cards.caption("Features in the top 10 of all three tasks.")


def _render_model_comparison(task: str, manifest: Dict) -> None:
    entry = (manifest.get("tasks") or {}).get(task, {})
    families = entry.get("families") or {}
    if not families:
        return
    cards.section("Model comparison (tuned families)",
                  f"Selected model: {entry.get('selected_family')} "
                  f"(chronological CV score {entry.get('selected_cv_score')}).")
    primary = entry.get("primary_metric", "rmse")
    rows = []
    for name, fam in families.items():
        vm = fam.get("val_metrics") or {}
        rows.append({
            "family": name,
            "cv_score": fam.get("cv_score"),
            "val_mae": vm.get("mae"),
            "val_rmse": vm.get("rmse"),
            "val_r2": vm.get("r2"),
            "val_score": vm.get(primary),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    params = entry.get("selected_best_params") or {}
    if params:
        with st.expander("Selected hyper-parameters"):
            st.json(params)


def _render_explainability(kind: str) -> None:
    cards.section("Explainability")
    if kind == "permutation":
        text = (
            "Permutation importance measures the drop in validation score when a single "
            "feature's values are shuffled: a larger value means the model relies on that "
            "feature more. It is model-agnostic and computed on the chronological "
            "validation split, so it reflects out-of-sample reliance rather than the "
            "training fit."
        )
    else:
        text = (
            "Built-in importance is the total gain contributed by each feature across the "
            "XGBoost ensemble's splits. It is fast and faithful to the fitted trees but can "
            "favour high-cardinality features, so it is shown alongside permutation "
            "importance rather than as the sole explanation."
        )
    cards.notice(text, accent=True)
    cards.notice(
        "Lag and rolling-window features dominate because traffic is strongly "
        "autocorrelated; this is expected for short-horizon forecasting and is why the "
        "engine reports residual-based confidence instead of claiming certainty."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pct(value: float, total: float):
    if not total:
        return None
    return round(abs(value) / total * 100.0, 1)
