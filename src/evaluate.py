"""FlowCast - Phase 7: evaluation metrics for classical baseline models.

Small, dependency-light helpers shared by the training module and the test
suite:

* :func:`regression_metrics` - MAE, RMSE, R2 and a zero-safe MAPE.
* :func:`classification_metrics` - accuracy, macro/weighted precision, recall
  and F1, confusion matrix and a full classification report.

No model training happens here and no dataset is modified.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn import metrics


def _as_1d_float(values) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def mean_absolute_percentage_error(
    y_true, y_pred, *, zero_policy: str = "exclude"
) -> Dict[str, object]:
    """Zero-safe MAPE.

    MAPE is undefined when an actual value is ``0`` (division by zero). The
    documented policy here is ``zero_policy="exclude"``: rows whose *actual*
    value is exactly zero are removed from the MAPE computation and their count
    is reported so the metric is never silently distorted.

    Returns a dict with ``mape`` (fraction, e.g. 0.12 = 12%), ``n_total``,
    ``n_evaluated`` and ``n_zero_excluded``. ``mape`` is ``None`` when no rows
    remain.
    """
    y_true = _as_1d_float(y_true)
    y_pred = _as_1d_float(y_pred)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[finite], y_pred[finite]

    denominator = np.abs(y_true)
    if zero_policy == "exclude":
        keep = denominator > 0
    elif zero_policy == "epsilon":
        denominator = np.where(denominator > 0, denominator, np.finfo(float).eps)
        keep = np.ones_like(denominator, dtype=bool)
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown zero_policy: {zero_policy!r}")

    n_total = int(y_true.size)
    n_zero = int((denominator == 0).sum()) if zero_policy == "exclude" else int((np.abs(y_true) == 0).sum())

    if keep.sum() == 0:
        return {"mape": None, "n_total": n_total, "n_evaluated": 0,
                "n_zero_excluded": n_zero, "zero_policy": zero_policy}

    mape = float(np.mean(np.abs(y_true[keep] - y_pred[keep]) / denominator[keep]))
    return {
        "mape": mape,
        "n_total": n_total,
        "n_evaluated": int(keep.sum()),
        "n_zero_excluded": n_zero,
        "zero_policy": zero_policy,
    }


def regression_metrics(y_true, y_pred, *, zero_policy: str = "exclude") -> Dict[str, object]:
    """MAE, RMSE, R2 and zero-safe MAPE for regression."""
    y_true = _as_1d_float(y_true)
    y_pred = _as_1d_float(y_pred)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true_f, y_pred_f = y_true[finite], y_pred[finite]

    if y_true_f.size == 0:
        raise ValueError("no finite (y_true, y_pred) pairs to evaluate")

    residuals = y_true_f - y_pred_f
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    r2 = float(metrics.r2_score(y_true_f, y_pred_f)) if y_true_f.size > 1 else float("nan")

    mape = mean_absolute_percentage_error(y_true_f, y_pred_f, zero_policy=zero_policy)
    return {
        "n": int(y_true_f.size),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape["mape"],
        "mape_n_evaluated": mape["n_evaluated"],
        "mape_n_zero_excluded": mape["n_zero_excluded"],
        "mape_zero_policy": mape["zero_policy"],
    }


def classification_metrics(
    y_true, y_pred, *, labels: Sequence[int], target_names: Sequence[str]
) -> Dict[str, object]:
    """Accuracy, macro/weighted precision-recall-F1 and the confusion matrix."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    labels = list(labels)

    cm = metrics.confusion_matrix(y_true, y_pred, labels=labels)
    report = metrics.classification_report(
        y_true, y_pred, labels=labels, target_names=list(target_names),
        zero_division=0, digits=4,
    )
    return {
        "n": int(y_true.size),
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "precision_macro": float(metrics.precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(metrics.recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(metrics.f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_weighted": float(metrics.precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "recall_weighted": float(metrics.recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "f1_weighted": float(metrics.f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "target_names": list(target_names),
        "classification_report": report,
    }


def round_floats(obj: object, ndigits: int = 4) -> object:
    """Recursively round floats for readable, stable JSON/report output."""
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, ndigits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if not np.isfinite(value) else round(value, ndigits)
    return obj
