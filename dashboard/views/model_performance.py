"""FlowCast dashboard - Model Performance view (Phase 16).

VIEW 5 - model analytics from the persisted Phase 9-12 evaluation artefacts:
MAE, RMSE, R2, MAPE and Macro-F1 / accuracy, classical-vs-deep-learning model
comparison, timing, and actual-versus-predicted results on the untouched test
split. No metric is fabricated: every number is read from a manifest or
recomputed with the same model the prediction engine uses.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from dashboard.components import cards
from dashboard.utils import data, figures, theme

_TASKS = {
    "traffic_volume": "Traffic volume (regression)",
    "avg_speed": "Average speed (regression)",
    "congestion": "Congestion (classification)",
}


def render() -> None:
    """Render the Model Performance view."""
    cards.section("Model performance", "Chronological test-split metrics from Phases 9-12.")

    try:
        benchmark = data.benchmark_manifest()
        classical = data.classical_manifest()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Evaluation artefacts unavailable: {exc}")
        return

    task = st.selectbox("Prediction task", list(_TASKS),
                        format_func=lambda t: _TASKS[t], key="perf_task")

    if task in ("traffic_volume", "avg_speed"):
        _render_regression(task, benchmark, classical)
    else:
        _render_congestion(classical)

    _render_accident(manifest)


# ---------------------------------------------------------------------------
# Regression tasks
# ---------------------------------------------------------------------------
def _render_regression(task: str, benchmark: Dict, classical: Dict) -> None:
    info = (benchmark.get("tasks") or {}).get(task, {})
    entries = info.get("entries") or []
    if not entries:
        cards.notice("No benchmark entries for this task.")
        return

    selected = (classical.get("selected") or {}).get(task, {}).get("test", {})
    cards.section("Selected engine model (test split)")
    cards.kpi_row([
        {"label": "MAE", "value": selected.get("mae")},
        {"label": "RMSE", "value": selected.get("rmse")},
        {"label": "R2", "value": selected.get("r2")},
        {"label": "MAPE", "value": _pct(selected.get("mape"))},
    ])

    cards.section("Model comparison (four contenders)",
                  f"Best overall on test RMSE: {info.get('best_overall')} "
                  f"(deep-learning gain {info.get('dl_improvement_pct')}% over best classical).")
    table = pd.DataFrame([{
        "model": e["label"], "family": e["family"],
        "mae": e["test_metrics"]["mae"], "rmse": e["test_metrics"]["rmse"],
        "r2": e["test_metrics"]["r2"], "mape": e["test_metrics"]["mape"],
        "train_s": e["train_seconds"], "inference_ms/1k": e["ms_per_1k"],
    } for e in entries])
    st.dataframe(table, use_container_width=True, hide_index=True)

    labels = [e["label"] for e in entries]
    rmses = [e["test_metrics"]["rmse"] for e in entries]
    st.plotly_chart(
        figures.model_bar(labels, rmses, title="Test RMSE by model",
                          y_title="RMSE", best=info.get("best_overall")),
        use_container_width=True,
    )

    st.plotly_chart(
        figures.timing_bar(
            labels,
            [e["train_seconds"] for e in entries],
            [e["ms_per_1k"] for e in entries],
            title="Training and inference cost",
        ),
        use_container_width=True,
    )

    # --- actual vs predicted (recomputed with the engine's selected model) ---
    cards.section("Actual vs predicted (test split)",
                  "Recomputed with the selected engine model on the untouched chronological test split.")
    try:
        y_true, y_pred = data.test_predictions(task)
    except Exception as exc:
        cards.notice(f"Could not recompute test predictions: {exc}")
        return

    sample = _sample(y_true, y_pred, 5000)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            figures.pred_vs_actual(sample[0], sample[1],
                                   title="Actual vs predicted",
                                   x_title="actual", y_title="predicted"),
            use_container_width=True,
        )
    with c2:
        residuals = [p - t for t, p in zip(*sample)]
        st.plotly_chart(figures.residual_hist(residuals, title="Residuals (predicted - actual)"),
                        use_container_width=True)

    _render_worst_residuals(entries)


def _render_worst_residuals(entries) -> None:
    frame = pd.DataFrame(entries[0].get("worst_residuals", []))
    if frame.empty:
        return
    with st.expander("Largest prediction errors (xgboost, test split)"):
        st.dataframe(frame, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Congestion task
# ---------------------------------------------------------------------------
def _render_congestion(classical: Dict) -> None:
    entry = ((classical.get("selected") or {}).get("congestion") or {}).get("test", {})
    if not entry:
        cards.notice("No congestion evaluation recorded.")
        return

    cards.section("Selected congestion classifier (test split)")
    cards.kpi_row([
        {"label": "Accuracy", "value": entry.get("accuracy")},
        {"label": "Macro-F1", "value": entry.get("f1_macro")},
        {"label": "Precision (macro)", "value": entry.get("precision_macro")},
        {"label": "Recall (macro)", "value": entry.get("recall_macro")},
    ])
    cards.kpi_row([
        {"label": "Weighted-F1", "value": entry.get("f1_weighted")},
        {"label": "Test rows", "value": entry.get("n")},
    ])

    cm = entry.get("confusion_matrix")
    names = entry.get("target_names") or list(theme.CONGESTION_ORDER)
    if cm:
        c1, c2 = st.columns([1, 1.1])
        with c1:
            st.plotly_chart(figures.confusion_heatmap(cm, names, title="Confusion matrix (test)"),
                            use_container_width=True)
        with c2:
            report = entry.get("classification_report", "")
            st.markdown("**Classification report**")
            st.code(report or "n/a", language="text")
    cards.notice(
        "Congestion is a 4-class problem; macro-F1 is the headline metric because "
        "the Severe class is rare. Future congestion (in other views) is derived "
        "from predicted speed rather than classified directly.",
    )


# ---------------------------------------------------------------------------
# Accident risk
# ---------------------------------------------------------------------------
def _render_accident(manifest: Dict) -> None:
    info = manifest.get("accident_risk") or {}
    if not info:
        return
    cards.section("Accident-risk classifier", "Binary classifier on the current-window accident target.")
    cards.kpi_row([
        {"label": "ROC-AUC (test)", "value": info.get("roc_auc_test")},
        {"label": "ROC-AUC (val)", "value": info.get("roc_auc_val")},
        {"label": "Avg precision (test)", "value": info.get("average_precision_test")},
        {"label": "Positive rate (train)", "value": info.get("positive_rate_train")},
    ])
    cards.notice(
        "Accident risk is a very rare event (positive rate < 1%), so ROC-AUC and "
        "average precision are reported honestly: the current scores are close to "
        "chance. The probability is surfaced as a weak signal, not a reliable "
        "predictor.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pct(value):
    return None if value is None else round(float(value) * 100.0, 2)


def _sample(y_true, y_pred, n):
    """Evenly thin large arrays for plotting while preserving the range."""
    total = len(y_true)
    if total <= n:
        return list(y_true), list(y_pred)
    step = max(total // n, 1)
    return list(y_true[::step]), list(y_pred[::step])
