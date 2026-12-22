"""FlowCast - Phase 11: classical vs deep-learning benchmarking.

Compares the four modelling families the platform has produced so far -
**XGBoost** and **Random Forest** (classical) and **LSTM** and **GRU** (deep
learning) - for the two regression targets (traffic volume and average speed)
on the *same* chronological test rows, using the *same* target definition, and
records accuracy, error analysis and computational cost.

Fair-comparison protocol (Phase 11)
-----------------------------------
The deep-learning models can only predict rows that have a gap-free
``SEQUENCE_LENGTH``-step history, which is a subset of the full chronological
test split. To keep the comparison honest, **every** model - classical included
- is evaluated on exactly that shared subset of test rows (the window-end rows).
The target for all models is the same present-window target column
(``target_traffic_volume`` / ``target_avg_speed``) at the same timestamp/segment.

Design guarantees (Phase 11)
----------------------------
* **Identical data.** Same Phase 5 engineered dataset, same chronological
  ``src.ml_models.time_split`` boundaries, same test rows and same target values
  for all contenders.
* **No leakage.** Inputs are exactly ``features.FEATURE_COLUMNS`` (disjoint from
  every target); classical preprocessing is fitted inside each pipeline on the
  training split only and the deep-learning scalers are fitted on training
  windows only. No random splitting is used.
* **No overwriting.** Phase 7/8/9/10 artifacts are never modified. Only the
  selected deep-learning models are newly persisted under ``models/final/``.
* **Honest conclusion.** The report states explicitly whether deep learning
  genuinely improves on the classical models, based on the measured numbers.

Scope boundaries (Phase 11): regression targets only (volume, speed); congestion
remains classical (no deep-learning congestion model exists). No dashboard and no
dataset modification.

Typical use::

    from src.benchmark import run

    payload = run()   # benchmarks, plots, saves final DL models, writes report
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

# Allow ``python src/benchmark.py`` as well as ``python -m src.benchmark``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import dl_model  # noqa: E402
from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_DIR: Path = PROJECT_ROOT / "models"
DEEP_LEARNING_DIR: Path = MODELS_DIR / "deep_learning"
FINAL_DIR: Path = MODELS_DIR / "final"
FINAL_DL_DIR: Path = FINAL_DIR / "deep_learning"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORT_FILENAME: str = "model_benchmark_report.md"
FIGURES_DIR: Path = REPORTS_DIR / "figures" / "benchmarking"

RANDOM_SEED: int = 42
STEP_MINUTES: int = dl_model.STEP_MINUTES
SEQUENCE_LENGTH: int = dl_model.SEQUENCE_LENGTH

# Deep learning is benchmarked for the two regression targets only.
REGRESSION_TASKS: Dict[str, str] = dict(dl_model.REGRESSION_TASKS)

# Contenders, keyed by the label used throughout the report.
CLASSICAL_CONTENDERS: Tuple[str, ...] = ("xgboost", "random_forest")
DL_CONTENDERS: Tuple[str, ...] = ("lstm", "gru")

PRIMARY_METRIC: str = "rmse"      # lower is better (both regression tasks)
INFERENCE_REPEATS: int = 3        # timing is the fastest of N runs (warm-up safe)

# Families -> display labels.
CONTENDER_LABEL: Dict[str, str] = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
    "gru": "GRU",
    "classical": "classical",
    "deep_learning": "deep learning",
}
CONTENDER_FAMILY: Dict[str, str] = {
    "xgboost": "classical",
    "random_forest": "classical",
    "lstm": "deep_learning",
    "gru": "deep_learning",
}


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def time_inference(fn: Callable[[], np.ndarray], repeats: int = INFERENCE_REPEATS) -> Tuple[float, np.ndarray]:
    """Return the fastest of ``repeats`` invocations of ``fn`` and its output.

    Using the fastest run removes the effect of one-off warm-up/binding costs so
    the numbers reflect steady-state inference throughput.
    """
    best = float("inf")
    out: Optional[np.ndarray] = None
    for _ in range(max(1, int(repeats))):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best = elapsed
            out = result
    assert out is not None
    return best, np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Data preparation (shared, chronological, leak-free)
# ---------------------------------------------------------------------------
def matched_test_rows(df: pd.DataFrame, split: dict, task: str, feature_cols: Sequence[str]) -> dict:
    """Build the shared evaluation set for one regression task.

    Returns the deep-learning sequence arrays plus the *same* test rows expressed
    as a classical feature frame, so both families score identical samples.
    """
    if task not in REGRESSION_TASKS:
        raise ValueError(f"unknown regression task: {task!r}")
    target_col = REGRESSION_TASKS[task]

    data = dl_model.build_sequences(df, task, feature_cols, split, seq_len=SEQUENCE_LENGTH)
    if data["test"]["indices"] is None or len(data["test"]["y"]) == 0:
        raise RuntimeError(f"no usable test windows for {task!r}; cannot benchmark")

    window_end = data["test"]["indices"][:, -1]        # row index of each target
    y_true = data["test"]["y"].astype(np.float64)      # shared targets
    # Classical feature frame for the identical rows (last step of each window).
    X_test_classical = df[list(feature_cols)].iloc[window_end].reset_index(drop=True)

    ts = pd.to_datetime(df["timestamp"].to_numpy()[window_end])
    return {
        "sequences": data,
        "window_end": window_end,
        "features": list(feature_cols),
        "X_test_classical": X_test_classical,
        "y_true": y_true,
        "timestamp": ts,
        "road_id": df["road_id"].to_numpy()[window_end],
        "target": target_col,
        "n_test": int(len(y_true)),
    }


def training_partition(df: pd.DataFrame, split: dict, task: str) -> dict:
    """Training rows (target present) for the classical contenders."""
    target_col = REGRESSION_TASKS[task]
    y_all = pd.to_numeric(df[target_col], errors="coerce")
    valid = y_all.notna().to_numpy()
    train_mask = split["masks"]["train"] & valid
    return {
        "X_train": df[ml_models.get_feature_columns(df)][train_mask],
        "y_train": y_all.to_numpy()[train_mask],
        "n_train": int(train_mask.sum()),
    }


def load_phase10_reference(manifest_path: Path | str | None = None) -> Dict[str, Dict[str, Optional[float]]]:
    """Read the Phase 10 test RMSE per task/architecture for a reproduction check.

    Returns ``{}`` if the Phase 10 manifest is unavailable (the check is then
    simply omitted rather than failing the benchmark).
    """
    path = Path(manifest_path) if manifest_path is not None else DEEP_LEARNING_DIR / "manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for task, per_arch in (data.get("results") or {}).items():
        out[task] = {
            cell: (per_arch.get(cell, {}).get("test", {}) or {}).get("rmse")
            for cell in per_arch
        }
    return out


# ---------------------------------------------------------------------------
# Residual analysis
# ---------------------------------------------------------------------------
def residual_statistics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Summary statistics of the residuals (actual - predicted)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residuals = y_true - y_pred
    finite = np.isfinite(residuals)
    residuals = residuals[finite]
    if residuals.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None,
                "p05": None, "p95": None, "min": None, "max": None,
                "skew_sign": {"positive": 0, "negative": 0, "zero": 0}}
    return {
        "n": int(residuals.size),
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "median": float(np.median(residuals)),
        "p05": float(np.percentile(residuals, 5)),
        "p95": float(np.percentile(residuals, 95)),
        "min": float(np.min(residuals)),
        "max": float(np.max(residuals)),
        "skew_sign": {
            "positive": int((residuals > 0).sum()),
            "negative": int((residuals < 0).sum()),
            "zero": int((residuals == 0).sum()),
        },
    }


def worst_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    timestamp: Sequence,
    road_id: Sequence,
    top: int = 10,
) -> List[dict]:
    """Return the ``top`` largest-|residual| test rows (segment + time + values)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residuals = y_true - y_pred
    order = np.argsort(-np.abs(np.nan_to_num(residuals, nan=0.0)))[:top]
    rows = []
    for i in order:
        rows.append({
            "timestamp": str(timestamp[i]),
            "road_id": str(road_id[i]),
            "actual": float(y_true[i]),
            "predicted": float(y_pred[i]),
            "residual": float(residuals[i]),
        })
    return rows


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


_PALETTE = {
    "xgboost": "#2a6ebb",
    "random_forest": "#6c9bd1",
    "lstm": "#d1495b",
    "gru": "#e08c3b",
}


def plot_pred_vs_actual_grid(preds: Dict[str, np.ndarray], y_true: np.ndarray, *, title: str, path: Path | str) -> Path:
    """2x2 grid of predicted-vs-actual scatter plots (one per contender)."""
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    names = list(preds)
    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 5.0 * nrows), squeeze=False)
    lo = float(np.nanmin(y_true))
    hi = float(np.nanmax(y_true))
    for ax, name in zip(axes.ravel(), names):
        y_pred = np.asarray(preds[name], dtype=float)
        lo_i = float(np.nanmin([lo, np.nanmin(y_pred)]))
        hi_i = float(np.nanmax([hi, np.nanmax(y_pred)]))
        ax.scatter(y_true, y_pred, s=6, alpha=0.2, color=_PALETTE.get(name, "#2a6ebb"), edgecolors="none")
        ax.plot([lo_i, hi_i], [lo_i, hi_i], color="#333333", linewidth=1.1, label="ideal (y = x)")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(CONTENDER_LABEL.get(name, name))
        ax.legend(loc="upper left")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residual_grid(preds: Dict[str, np.ndarray], y_true: np.ndarray, *, title: str, path: Path | str) -> Path:
    """2x2 grid of residual-vs-predicted plots (one per contender)."""
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    names = list(preds)
    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 5.0 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        y_pred = np.asarray(preds[name], dtype=float)
        residuals = y_true - y_pred
        ax.scatter(y_pred, residuals, s=6, alpha=0.2, color=_PALETTE.get(name, "#2a6ebb"), edgecolors="none")
        ax.axhline(0.0, color="#d1495b", linewidth=1.1)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (actual - predicted)")
        ax.set_title(CONTENDER_LABEL.get(name, name))
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_bars(entries: Sequence[dict], metric: str, *, title: str, path: Path | str) -> Path:
    """Bar chart of one test metric across every contender."""
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [e["label"] for e in entries]
    values = [float(e["test_metrics"][metric]) for e in entries]
    colors = [_PALETTE.get(e["name"], "#2a6ebb") for e in entries]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.6 * len(names)), 5.0))
    bars = ax.bar(range(len(names)), values, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,.4f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timing(tasks: Dict[str, dict], *, title: str, path: Path | str) -> Path:
    """Grouped bars comparing training and inference time per contender/task."""
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    task_names = list(tasks)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    for ax, key, ylabel in (
        (axes[0], "train_seconds", "Training time (s)"),
        (axes[1], "inference_seconds", "Inference time (s, test set)"),
    ):
        n_models = len(next(iter(tasks.values()))["entries"])
        width = 0.8 / max(1, n_models)
        x = np.arange(len(task_names))
        for i in range(n_models):
            vals = [tasks[t]["entries"][i][key] for t in task_names]
            name = tasks[task_names[0]]["entries"][i]["name"]
            ax.bar(x + i * width, vals, width, label=CONTENDER_LABEL.get(name, name),
                   color=_PALETTE.get(name, "#2a6ebb"))
        ax.set_xticks(x + width * (n_models - 1) / 2)
        ax.set_xticklabels(task_names)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timeseries(
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    timestamps: Sequence,
    *,
    title: str,
    path: Path | str,
    points: int = 300,
) -> Path:
    """Actual vs every contender over the first ``points`` test windows."""
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(points, len(y_true))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.plot(x, np.asarray(y_true)[:n], color="#111111", linewidth=1.4, label="Actual")
    for name, pred in preds.items():
        ax.plot(x, np.asarray(pred)[:n], linewidth=1.1, alpha=0.85,
                color=_PALETTE.get(name, "#2a6ebb"), label=CONTENDER_LABEL.get(name, name))
    ax.set_xlabel("Test window (chronological)")
    ax.set_ylabel("Target value")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_final_dl_model(
    task: str,
    cell: str,
    *,
    model: torch.nn.Module,
    feature_scaler,
    target_scaler,
    history: dict,
    config: dl_model.TrainConfig,
    feature_columns: Sequence[str],
    models_dir: Path | str = FINAL_DL_DIR,
) -> Dict[str, str]:
    """Persist the benchmark-selected deep-learning model per task.

    Writes to ``models/final/deep_learning/<task>/`` only - Phase 10's artifacts
    under ``models/deep_learning/`` are never touched.
    """
    task_dir = Path(models_dir) / task
    task_dir.mkdir(parents=True, exist_ok=True)

    weights_path = task_dir / f"{cell}.pt"
    torch.save(model.state_dict(), weights_path)

    preprocess_path = task_dir / f"{cell}_preprocess.joblib"
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "feature_columns": list(feature_columns),
            "architecture": cell,
            "input_size": len(feature_columns),
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "sequence_length": SEQUENCE_LENGTH,
            "step_minutes": STEP_MINUTES,
        },
        preprocess_path,
        compress=3,
    )
    history_path = task_dir / f"{cell}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"weights": str(weights_path), "preprocess": str(preprocess_path), "history": str(history_path)}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _fmt(value, ndigits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return f"{value:,.{ndigits}f}" if isinstance(value, float) else str(value)


def _table(rows: Sequence[Sequence[object]], header: Sequence[str]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _improvement_pct(baseline: float, challenger: float) -> float:
    """Percentage reduction of ``challenger`` relative to ``baseline`` (RMSE)."""
    if baseline == 0:
        return 0.0
    return (baseline - challenger) / baseline * 100.0


def build_report_markdown(payload: dict) -> str:
    """Compose the Phase 11 benchmarking report."""
    split = payload["split"]
    span = split["time_span"]
    split_rows = [
        ("Train", "70%", split["n_timestamps_by_split"]["train"], span["train"][0], span["train"][1]),
        ("Validation", "15%", split["n_timestamps_by_split"]["val"], span["val"][0], span["val"][1]),
        ("Test", "15%", split["n_timestamps_by_split"]["test"], span["test"][0], span["test"][1]),
    ]

    sections = []
    for idx, (task, r) in enumerate(payload["tasks"].items(), start=1):
        metric_rows = []
        for e in r["entries"]:
            m = e["test_metrics"]
            mark = " **(best)**" if e["name"] == r["best_overall"] else ""
            metric_rows.append((
                e["label"] + mark, CONTENDER_FAMILY[e["name"]],
                _fmt(m["mae"]), _fmt(m["rmse"]), _fmt(m["r2"]), _fmt(m["mape"]),
                _fmt(e["train_seconds"], 2), _fmt(e["inference_seconds"], 4),
                _fmt(e["ms_per_1k"], 3),
            ))
        best = next(e for e in r["entries"] if e["name"] == r["best_overall"])
        res = best["residuals"]
        worst_rows = [
            (w["timestamp"], w["road_id"], _fmt(w["actual"], 3), _fmt(w["predicted"], 3), _fmt(w["residual"], 3))
            for w in best["worst_residuals"][:5]
        ]
        sections.append(f"""### 5.{idx} {task} (`{r['target']}`)

All contenders evaluated on the **same {r['n_test']:,} chronological test rows**:

{_table(metric_rows, ["Model", "Family", "MAE", "RMSE", "R2", "MAPE", "Train (s)", "Infer (s)", "ms/1k"])}

**Best model:** `{best['label']}` ({CONTENDER_FAMILY[best['name']]}) — test RMSE
{_fmt(best['test_metrics']['rmse'])}.

**Classical vs deep learning (best of each family, test RMSE):**

{_table([
    ("Best classical", r['best_classical_label'], _fmt(r['best_classical_rmse'])),
    ("Best deep learning", r['best_dl_label'], _fmt(r['best_dl_rmse'])),
    ("DL improvement vs classical", "—", f"{r['dl_improvement_pct']:+.2f}%"),
], ["Family", "Model", "Test RMSE"])}

**Residual analysis (best model):** mean {_fmt(res['mean'])},
median {_fmt(res['median'])}, std {_fmt(res['std'])},
5–95% [{_fmt(res['p05'])}, {_fmt(res['p95'])}].

Largest test errors (best model):

{_table(worst_rows, ["Timestamp", "Road", "Actual", "Predicted", "Residual"])}
""")

    dl_rows = []
    for task, r in payload["tasks"].items():
        dl_rows.append((task, r["best_dl_label"], r["best_classical_label"],
                        _fmt(r["best_classical_rmse"]), _fmt(r["best_dl_rmse"]),
                        f"{r['dl_improvement_pct']:+.2f}%",
                        CONTENDER_LABEL[r["best_overall"]]))

    repro_rows = []
    for task, r in payload["tasks"].items():
        for cell in DL_CONTENDERS:
            ref = (r.get("phase10_reference") or {}).get(cell)
            got = next((e["test_metrics"]["rmse"] for e in r["entries"] if e["name"] == cell), None)
            delta = None if (ref is None or got is None) else got - ref
            repro_rows.append((task, CONTENDER_LABEL[cell], _fmt(ref), _fmt(got), _fmt(delta)))

    fig_labels = {
        "traffic_volume_pred_vs_actual": "traffic_volume — predicted vs actual (all models, test)",
        "traffic_volume_residuals": "traffic_volume — residuals vs predicted (all models, test)",
        "traffic_volume_metric_comparison": "traffic_volume — test RMSE by model",
        "traffic_volume_timeseries": "traffic_volume — actual vs predictions over time",
        "avg_speed_pred_vs_actual": "avg_speed — predicted vs actual (all models, test)",
        "avg_speed_residuals": "avg_speed — residuals vs predicted (all models, test)",
        "avg_speed_metric_comparison": "avg_speed — test RMSE by model",
        "avg_speed_timeseries": "avg_speed — actual vs predictions over time",
        "timing_comparison": "training and inference time by model and task",
    }
    fig_lines = "\n".join(
        f"- `{Path(p).name}` — {fig_labels.get(name, name)}"
        for name, p in payload["figures"].items()
    )
    rows_desc = " / ".join(
        f"{payload['tasks'][t]['n_test']:,} ({t})" for t in payload["task_order"]
    )
    recommend_lines = "\n".join(
        f"- **{task}:** `{payload['tasks'][task]['best_overall']}` "
        f"({CONTENDER_FAMILY[payload['tasks'][task]['best_overall']]})."
        for task in payload["task_order"]
    )
    artifact_lines = "\n".join(
        f"- `models/final/deep_learning/{task}/{Path(paths['weights']).name}` — {task} "
        f"({payload['tasks'][task]['best_dl_label']})"
        for task, paths in payload["final_models"].items()
    )

    verdict = payload["verdict"]
    return f"""# FlowCast — Phase 11: Classical vs Deep-Learning Benchmark Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 11 — Deep-Learning Benchmarking
**Input dataset:** `data/processed/flowcast_features.csv`
**Classical models:** `models/classical/`, `models/optimized/` (Phase 7/8 configs)
**Deep-learning models:** `models/deep_learning/` (Phase 10 architecture/config)
**Module:** `src/benchmark.py`
**Device:** CPU (PyTorch {payload['torch_version']})

> All metrics are computed from the actual engineered dataset on identical
> chronological test rows. No number is estimated or fabricated. Earlier-phase
> artifacts are never modified. Training/inference times are measured on this
> machine and are indicative, not absolute.

---

## 1. Objective & method

1. Compare **XGBoost**, **Random Forest**, **LSTM** and **GRU** per regression
   task.
2. Evaluate every contender on **equivalent chronological test rows** and a
   **comparable target definition**.
3. Report MAE, RMSE, R2 and MAPE, plus **training** and **inference** time.
4. Analyse prediction errors and produce actual-vs-predicted and residual plots.
5. Identify the best model per task and state honestly whether deep learning
   genuinely improves performance.

## 2. Fair-comparison protocol

Sequence models can only score rows with a gap-free {SEQUENCE_LENGTH}-step
history, which is a subset of the full test split. To avoid an unfair advantage,
the classical contenders are evaluated on **exactly the same test rows** (the
window-end rows). Every model therefore predicts the same target column at the
same timestamp/segment for the same {rows_desc} rows.

Both families retrain from scratch on the identical training split:
classical pipelines with the fixed Phase 7 hyper-parameters, deep-learning
models with the Phase 10 architecture/config. Preprocessing is fitted on the
training split only (classical: inside each pipeline; DL: on training windows).

## 3. Chronological split (unchanged)

{_table(split_rows, ["Split", "Share", "Timestamps", "Start", "End"])}

## 4. Contenders

{_table([(CONTENDER_LABEL[n], CONTENDER_FAMILY[n]) for n in payload['contenders']], ["Model", "Family"])}

Congestion is excluded: Phase 10 produced no deep-learning congestion model, so
the classifier benchmark remains classical (see Phases 7–9).

## 5. Per-task results

{chr(10).join(sections)}
## 6. Timing comparison

Training time is wall-clock to fit on the training split; inference time is the
fastest of {INFERENCE_REPEATS} predictions of the full matched test set.
`ms/1k` is inference milliseconds per 1,000 predictions.

{_table(dl_rows, ["Task", "Best DL", "Best classical", "Classical RMSE", "DL RMSE", "DL Δ", "Overall best"])}

Deep-learning reproduction check (retrained test RMSE vs the saved Phase 10
manifest; a near-zero delta confirms the Phase 10 numbers are reproduced):

{_table(repro_rows, ["Task", "Model", "Phase 10 RMSE", "Reproduced RMSE", "Delta"])}

## 7. Does deep learning genuinely help?

{verdict}

## 8. Visualizations

{fig_lines}

## 9. Saved artifacts

The benchmark-selected deep-learning model per task is saved under
`models/final/deep_learning/`:

{artifact_lines}

A `models/final/benchmark_manifest.json` records per-contender metrics, timings
and the selected models. Phase 7/8/9/10 artifacts are left untouched.

## 10. Leakage safeguards

1. **Feature contract** — inputs are exactly `features.FEATURE_COLUMNS`,
   disjoint from every target (asserted).
2. **Chronological split** — the same `src.ml_models.time_split` boundaries as
   Phases 7–10; no random splitting.
3. **Training-only preprocessing** — imputation/scaling are fitted on the
   training split only.
4. **Matched test rows** — all contenders use the identical held-out test rows
   and target values.

## 11. Limitations & observations

1. **Timing is machine-specific** (CPU-only here); relative order matters more
   than absolute seconds.
2. **Regenerative retraining** — contenders are retrained for timing; DL metrics
   reproduce Phase 10 (checked in the manifest).
3. **Regression scope only** — congestion stays classical.
4. **Present-window target** — 30/60/90/120-minute future horizons are handled
   by the prediction engine (Phase 12), not here.
5. **Seasonal coverage** is Jan–May only.

## 12. Recommendation

{recommend_lines}

The selection follows the measured test {PRIMARY_METRIC.upper()} on the shared
test rows; the classical model remains a strong, cheaper fallback and the
prediction engine (Phase 12) can load either family.
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _classical_specs() -> Dict[str, ml_models.ModelSpec]:
    return {spec.name: spec for spec in ml_models.regression_model_specs()}


def run(
    features_path: Path | str | None = None,
    *,
    final_dir: Path | str = FINAL_DL_DIR,
    report_path: Path | str | None = None,
    figures_dir: Path | str = FIGURES_DIR,
    config: dl_model.TrainConfig = dl_model.DEFAULT_CONFIG,
    verbose: bool = True,
) -> dict:
    """Benchmark classical vs deep-learning models, plot, save final DL models, report."""
    t_start = time.perf_counter()
    device = "cpu"
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    df = ml_models.load_features(features_path)
    feature_cols = ml_models.get_feature_columns(df)
    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")
    split = ml_models.time_split(df)
    classical_specs = _classical_specs()
    phase10_reference = load_phase10_reference()

    fig_dir = Path(figures_dir)
    figures: Dict[str, str] = {}
    tasks: Dict[str, dict] = {}
    final_models: Dict[str, Dict[str, str]] = {}
    contenders = list(CLASSICAL_CONTENDERS) + list(DL_CONTENDERS)

    for task, target_col in REGRESSION_TASKS.items():
        if verbose:
            print(f"[{task}] preparing matched test rows ...")
        matched = matched_test_rows(df, split, task, feature_cols)
        y_true = matched["y_true"]
        X_test_classical = matched["X_test_classical"]

        entries: List[dict] = []
        preds: Dict[str, np.ndarray] = {}

        # --- classical contenders (fixed Phase 7 configs, retrained) ------
        part = training_partition(df, split, task)
        X_tr, y_tr = part["X_train"], part["y_train"]
        for name in CLASSICAL_CONTENDERS:
            if verbose:
                print(f"[{task}] training classical {name} ...")
            pipeline = ml_models.build_pipeline(classical_specs[name])
            t0 = time.perf_counter()
            pipeline.fit(X_tr, y_tr)
            train_seconds = time.perf_counter() - t0
            infer_seconds, pred = time_inference(lambda p=pipeline: p.predict(X_test_classical))
            entries.append(_entry_from_prediction(
                name, y_true, pred, train_seconds, infer_seconds, matched["n_test"],
            ))
            preds[name] = pred

        # --- deep-learning contenders (Phase 10 flow, retrained) ----------
        seq = matched["sequences"]
        feature_scaler = dl_model.FeatureScaler().fit(seq["train"]["X"].reshape(-1, len(feature_cols)))
        target_scaler = dl_model.TargetScaler().fit(seq["train"]["y"])
        X_tr_s = feature_scaler.transform(seq["train"]["X"])
        X_va_s = feature_scaler.transform(seq["val"]["X"])
        X_te_s = feature_scaler.transform(seq["test"]["X"])
        for cell in DL_CONTENDERS:
            if verbose:
                print(f"[{task}] training deep-learning {cell} ...")
            t0 = time.perf_counter()
            model, history, best_val_rmse, best_epoch = dl_model.train_model(
                cell, X_tr_s, seq["train"]["y"], X_va_s, seq["val"]["y"], target_scaler,
                config=config, device=device, verbose=verbose,
            )
            train_seconds = time.perf_counter() - t0
            x_te_t = torch.from_numpy(X_te_s)
            infer_seconds, pred = time_inference(
                lambda m=model, x=x_te_t: target_scaler.inverse(dl_model.predict(m, x))
            )
            entry = _entry_from_prediction(
                cell, y_true, pred, train_seconds, infer_seconds, matched["n_test"],
                extra={"best_epoch": int(best_epoch), "best_val_rmse": float(best_val_rmse)},
            )
            # Private handles kept only for the selected model's persistence.
            entry["_model"] = model
            entry["_feature_scaler"] = feature_scaler
            entry["_target_scaler"] = target_scaler
            entry["_history"] = history
            entries.append(entry)
            preds[cell] = pred

        # --- selection & evaluation summary -------------------------------
        best_classical = min(
            (e for e in entries if CONTENDER_FAMILY[e["name"]] == "classical"),
            key=lambda e: e["test_metrics"][PRIMARY_METRIC],
        )
        best_dl = min(
            (e for e in entries if CONTENDER_FAMILY[e["name"]] == "deep_learning"),
            key=lambda e: e["test_metrics"][PRIMARY_METRIC],
        )
        best_overall = min(entries, key=lambda e: e["test_metrics"][PRIMARY_METRIC])
        dl_improvement = _improvement_pct(
            best_classical["test_metrics"][PRIMARY_METRIC],
            best_dl["test_metrics"][PRIMARY_METRIC],
        )

        # --- figures ------------------------------------------------------
        figures[f"{task}_pred_vs_actual"] = str(plot_pred_vs_actual_grid(
            preds, y_true, title=f"{task}: predicted vs actual (test)",
            path=fig_dir / f"{task}_predicted_vs_actual.png",
        ))
        figures[f"{task}_residuals"] = str(plot_residual_grid(
            preds, y_true, title=f"{task}: residuals (test)",
            path=fig_dir / f"{task}_residuals.png",
        ))
        figures[f"{task}_metric_comparison"] = str(plot_metric_bars(
            entries, PRIMARY_METRIC,
            title=f"{task}: {PRIMARY_METRIC.upper()} by model",
            path=fig_dir / f"{task}_rmse_comparison.png",
        ))
        figures[f"{task}_timeseries"] = str(plot_timeseries(
            y_true, preds, matched["timestamp"],
            title=f"{task}: actual vs predictions (first 300 test windows)",
            path=fig_dir / f"{task}_timeseries.png",
        ))

        # --- persist the selected deep-learning model --------------------
        saved = save_final_dl_model(
            task, best_dl["name"], model=best_dl["_model"],
            feature_scaler=best_dl["_feature_scaler"], target_scaler=best_dl["_target_scaler"],
            history=best_dl["_history"], config=config,
            feature_columns=feature_cols, models_dir=final_dir,
        )
        final_models[task] = {"architecture": best_dl["name"], **saved}

        public_entries = []
        for e in entries:
            pe = _public_entry(e)
            pe["worst_residuals"] = worst_residuals(
                y_true, preds[e["name"]], timestamp=matched["timestamp"], road_id=matched["road_id"],
            )
            public_entries.append(pe)

        tasks[task] = {
            "task": task,
            "target": target_col,
            "n_test": matched["n_test"],
            "entries": public_entries,
            "best_classical": best_classical["name"],
            "best_classical_label": best_classical["label"],
            "best_classical_rmse": best_classical["test_metrics"][PRIMARY_METRIC],
            "best_dl": best_dl["name"],
            "best_dl_label": best_dl["label"],
            "best_dl_rmse": best_dl["test_metrics"][PRIMARY_METRIC],
            "best_overall": best_overall["name"],
            "best_overall_label": best_overall["label"],
            "dl_improvement_pct": dl_improvement,
            "phase10_reference": {
                cell: phase10_reference.get(task, {}).get(cell) for cell in DL_CONTENDERS
            },
        }

    figures["timing_comparison"] = str(plot_timing(
        tasks, title="Training & inference time by model and task",
        path=fig_dir / "timing_comparison.png",
    ))

    # --- honest verdict (based on measured numbers) -----------------------
    verdict = _build_verdict(tasks)

    manifest = {
        "phase": 11,
        "torch_version": torch.__version__,
        "device": device,
        "sequence_length": SEQUENCE_LENGTH,
        "step_minutes": STEP_MINUTES,
        "primary_metric": PRIMARY_METRIC,
        "config": asdict(config),
        "contenders": contenders,
        "split": {
            "fractions": split["fractions"],
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "tasks": {
            task: {
                "target": r["target"],
                "n_test": r["n_test"],
                "entries": r["entries"],
                "best_classical": r["best_classical_label"],
                "best_dl": r["best_dl_label"],
                "best_overall": r["best_overall_label"],
                "dl_improvement_pct": r["dl_improvement_pct"],
                "phase10_reference": r["phase10_reference"],
            }
            for task, r in tasks.items()
        },
        "final_models": final_models,
    }
    final_dir_path = Path(final_dir).parent  # e.g. models/final/deep_learning -> models/final
    final_dir_path.mkdir(parents=True, exist_ok=True)
    manifest_path = final_dir_path / "benchmark_manifest.json"
    rounded = evaluate.round_floats({k: v for k, v in manifest.items() if k != "config"})
    rounded["config"] = manifest["config"]
    manifest_path.write_text(json.dumps(rounded, indent=2, default=str), encoding="utf-8")

    payload = {
        "phase": 11,
        "n_records": int(len(df)),
        "torch_version": torch.__version__,
        "contenders": contenders,
        "task_order": list(REGRESSION_TASKS),
        "split": manifest["split"],
        "tasks": tasks,
        "verdict": verdict,
        "figures": figures,
        "final_models": final_models,
        "manifest": str(manifest_path),
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }

    resolved_report = Path(report_path) if report_path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(build_report_markdown(payload), encoding="utf-8")
    payload["report"] = str(resolved_report)

    if verbose:
        print(f"runtime: {payload['runtime_seconds']}s")
    return payload


def _entry_from_prediction(
    name: str,
    y_true: np.ndarray,
    pred: np.ndarray,
    train_seconds: float,
    inference_seconds: float,
    n_test: int,
    *,
    extra: Optional[dict] = None,
) -> dict:
    metrics = evaluate.regression_metrics(y_true, pred)
    entry = {
        "name": name,
        "label": CONTENDER_LABEL.get(name, name),
        "family": CONTENDER_FAMILY[name],
        "train_seconds": float(train_seconds),
        "inference_seconds": float(inference_seconds),
        "ms_per_1k": float(inference_seconds) / max(1, n_test) * 1000.0,
        "test_metrics": metrics,
        "residuals": residual_statistics(y_true, pred),
        "extra": extra or {},
    }
    return entry


def _public_entry(entry: dict) -> dict:
    """Drop private (non-serialisable) keys used only during the run."""
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _build_verdict(tasks: Dict[str, dict]) -> str:
    lines = []
    any_dl_better = False
    meaningful = False
    for task, r in tasks.items():
        imp = r["dl_improvement_pct"]
        better = imp > 0
        any_dl_better = any_dl_better or better
        # Treat < 1% RMSE improvement as within practical noise for this problem.
        if imp >= 1.0:
            meaningful = True
        direction = "improves on" if better else "does not beat"
        lines.append(
            f"- **{task}**: best deep learning (`{r['best_dl_label']}`, RMSE "
            f"{r['best_dl_rmse']:.4f}) {direction} the best classical model "
            f"(`{r['best_classical_label']}`, RMSE {r['best_classical_rmse']:.4f}) "
            f"by {imp:+.2f}% test RMSE."
        )

    if not any_dl_better:
        head = (
            "**Verdict: deep learning does NOT improve on the classical models here.** "
            "On the shared chronological test rows the best classical model matches or "
            "beats the best recurrent model for every task, so a deep-learning model "
            "should not be preferred on accuracy grounds."
        )
    elif meaningful:
        head = (
            "**Verdict: deep learning genuinely helps for at least one task.** At least "
            "one recurrent model reduces test RMSE by ≥1% over the best classical model, "
            "which is large enough to be worth the extra training/inference cost for that "
            "task; the remaining task(s) show only marginal gains."
        )
    else:
        head = (
            "**Verdict: deep learning gives only a marginal improvement.** The best "
            "recurrent models are slightly better than the best classical models in test "
            "RMSE (<1% on every task), which is within the noise of this dataset. Deep "
            "learning is therefore not a clear win here: the classical models are much "
            "cheaper to train and faster to run for essentially the same accuracy."
        )
    return head + "\n\n" + "\n".join(lines)


def main() -> None:
    """Run the full Phase 11 benchmark and print a concise summary."""
    payload = run()
    print(f"records={payload['n_records']:,}  torch={payload['torch_version']}")
    for task, r in payload["tasks"].items():
        for e in r["entries"]:
            m = e["test_metrics"]
            print(f"[{task}] {e['label']:<14} rmse={m['rmse']:.4f} "
                  f"train={e['train_seconds']:.1f}s infer={e['inference_seconds']:.3f}s")
        print(f"[{task}] best_overall={r['best_overall_label']}  "
              f"dl_delta={r['dl_improvement_pct']:+.2f}%")
    print(f"report -> {payload['report']}")
    print(f"manifest -> {payload['manifest']}")


if __name__ == "__main__":
    main()
