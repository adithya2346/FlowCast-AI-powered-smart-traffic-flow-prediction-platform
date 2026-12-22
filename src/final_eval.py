"""FlowCast - Phase 9: final classical ML evaluation.

Reviews every classical candidate produced so far - the four Phase 7 baselines
per task and the two Phase 8 optimized families per task - re-scores them on the
*same* chronological validation split used for model selection, selects the best
model per task, and only then evaluates the selected models on the untouched
chronological test split.

Design guarantees (Phase 9)
---------------------------
* **Read-only on earlier phases.** Candidate pipelines are loaded with
  ``joblib`` from ``models/classical/`` and ``models/optimized/`` and are never
  retrained or overwritten.
* **Identical chronological split.** ``src.ml_models.time_split`` is reused, so
  the 70/15/15 timestamp boundaries match Phases 7 and 8 exactly.
* **Selection on validation only.** The best model per task is chosen by the
  validation primary metric (RMSE, lower is better, for regression; macro F1,
  higher is better, for congestion). The test split is *not* used to choose.
* **No leakage.** The feature matrix is exactly ``features.FEATURE_COLUMNS``
  (disjoint from every target); no random splitting is used.

Scope boundaries (Phase 9): no deep learning (that is Phase 10), no dashboard,
no random train/test splitting, no test-data selection, no dataset modification.

Typical use::

    from src.final_eval import run

    payload = run()   # compares, selects, evaluates, saves, writes the report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

# Allow ``python src/final_eval.py`` as well as ``python -m src.final_eval``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402
from src import optimize as _optimize  # noqa: E402


def _register_pickle_aliases() -> None:
    """Make Phase 8 optimised pickles loadable from any entry point.

    Phase 8's ``BalancedXGBClassifier`` lives in ``src/optimize.py``. The model
    was pickled while that module ran as ``__main__``, so the pickle records the
    class under ``__main__.BalancedXGBClassifier``. Unpickling from any other
    entry point (this module, a test runner, ...) would fail with
    ``AttributeError: Can't get attribute 'BalancedXGBClassifier'``. Aliasing the
    real class into ``__main__`` makes those artifacts readable without touching
    or re-saving any Phase 8 file.
    """
    import __main__

    for name in ("BalancedXGBClassifier", "TimestampGroupTimeSeriesSplit"):
        cls = getattr(_optimize, name, None)
        if cls is not None and not hasattr(__main__, name):
            setattr(__main__, name, cls)


_register_pickle_aliases()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_FILENAME: str = "flowcast_features.csv"
BASELINE_MODELS_DIR: Path = PROJECT_ROOT / "models" / "classical"
OPTIMIZED_MODELS_DIR: Path = PROJECT_ROOT / "models" / "optimized"
FINAL_MODELS_DIR: Path = PROJECT_ROOT / "models" / "final" / "classical"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORT_FILENAME: str = "final_ml_evaluation_report.md"
FIGURES_DIR: Path = REPORTS_DIR / "figures" / "final_ml"

RANDOM_SEED: int = 42

# Candidate model file names, by phase and task.
BASELINE_MODEL_NAMES: Dict[str, Tuple[str, ...]] = {
    "traffic_volume": ("dummy_regressor", "linear_regression", "random_forest", "xgboost"),
    "avg_speed": ("dummy_regressor", "linear_regression", "random_forest", "xgboost"),
    "congestion": ("dummy_classifier", "logistic_regression", "random_forest", "xgboost"),
}
OPTIMIZED_MODEL_NAMES: Tuple[str, ...] = ("xgboost", "random_forest")

REGRESSION_TASKS: Dict[str, str] = dict(ml_models.REGRESSION_TASKS)
CLASSIFICATION_TASKS: Dict[str, str] = dict(ml_models.CLASSIFICATION_TASKS)
ALL_TASKS: Tuple[str, ...] = tuple(REGRESSION_TASKS) + tuple(CLASSIFICATION_TASKS)
PRIMARY_METRIC: Dict[str, str] = dict(ml_models.PRIMARY_METRIC)


# ---------------------------------------------------------------------------
# Loading (read-only)
# ---------------------------------------------------------------------------
def load_features(path: Path | str | None = None) -> pd.DataFrame:
    """Load the Phase 5 engineered dataset (read-only)."""
    return ml_models.load_features(path)


def get_feature_columns(df: Optional[pd.DataFrame] = None) -> List[str]:
    return ml_models.get_feature_columns(df)


def load_candidates(task: str) -> List[dict]:
    """Load every saved classical candidate pipeline for ``task``.

    Phase 7 baselines first, then Phase 8 optimized families. Each entry is a
    dict with ``label``, ``phase``, ``path`` and the loaded ``pipeline``.
    """
    if task not in ALL_TASKS:
        raise ValueError(f"unknown task: {task!r}")

    candidates: List[dict] = []
    for name in BASELINE_MODEL_NAMES[task]:
        path = BASELINE_MODELS_DIR / task / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Phase 7 model not found: {path}")
        candidates.append(
            {"label": f"P7 {name}", "phase": 7, "path": str(path), "pipeline": joblib.load(path)}
        )

    for name in OPTIMIZED_MODEL_NAMES:
        path = OPTIMIZED_MODELS_DIR / task / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Phase 8 model not found: {path}")
        candidates.append(
            {"label": f"P8 {name}", "phase": 8, "path": str(path), "pipeline": joblib.load(path)}
        )
    return candidates


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _partition(df: pd.DataFrame, split: dict, target_col: str, *, task: str) -> dict:
    """train/val/test masks for one task's target (missing targets dropped)."""
    if task in CLASSIFICATION_TASKS:
        y = df[target_col].map(ml_models.CONGESTION_LABEL_MAP)
    else:
        y = pd.to_numeric(df[target_col], errors="coerce")
    valid = pd.Series(y).notna().to_numpy()
    masks = {name: split["masks"][name] & valid for name in ("train", "val", "test")}
    return {"y": y, "masks": masks, "rows": {k: int(v.sum()) for k, v in masks.items()}}


def _score(pipeline, X, y, *, task: str) -> Dict[str, object]:
    pred = pipeline.predict(X)
    if task in CLASSIFICATION_TASKS:
        return evaluate.classification_metrics(
            np.asarray(y).astype(int), np.asarray(pred).astype(int),
            labels=list(ml_models.CONGESTION_LABELS),
            target_names=list(ml_models.CONGESTION_ORDER),
        )
    return evaluate.regression_metrics(y, pred)


def evaluate_candidates(
    df: pd.DataFrame, split: dict, task: str, candidates: Sequence[dict], feature_cols: List[str]
) -> dict:
    """Re-score every candidate on the shared validation and test splits.

    Selection uses ``val`` only; the ``test`` metrics are recorded for the final
    report and are never used to choose the model.
    """
    target_col = REGRESSION_TASKS.get(task) or CLASSIFICATION_TASKS[task]
    part = _partition(df, split, target_col, task=task)
    m = part["masks"]
    y = part["y"]
    X = df[feature_cols]

    is_clf = task in CLASSIFICATION_TASKS
    X_va, X_te = X[m["val"]], X[m["test"]]
    if is_clf:
        y_va = y[m["val"]].astype(int).to_numpy()
        y_te = y[m["test"]].astype(int).to_numpy()
    else:
        y_va = pd.to_numeric(y[m["val"]], errors="coerce").to_numpy()
        y_te = pd.to_numeric(y[m["test"]], errors="coerce").to_numpy()

    rows = []
    for c in candidates:
        pipe = c["pipeline"]
        val_metrics = _score(pipe, X_va, y_va, task=task)
        test_pred = pipe.predict(X_te)
        if is_clf:
            test_metrics = evaluate.classification_metrics(
                y_te, np.asarray(test_pred).astype(int),
                labels=list(ml_models.CONGESTION_LABELS),
                target_names=list(ml_models.CONGESTION_ORDER),
            )
        else:
            test_metrics = evaluate.regression_metrics(y_te, test_pred)
        finite = bool(np.isfinite(np.asarray(test_pred, dtype=float)).all())
        rows.append({
            "label": c["label"],
            "phase": c["phase"],
            "path": c["path"],
            "val": val_metrics,
            "test": test_metrics,
            "test_predictions_finite": finite,
        })

    return {
        "task": task,
        "kind": "classification" if is_clf else "regression",
        "target": target_col,
        "primary_metric": PRIMARY_METRIC[task],
        "rows": rows,
        "partition": part["rows"],
    }


def _primary(value: Dict[str, object], metric: str) -> float:
    raw = value[metric]
    return float("inf") if raw is None else float(raw)


def select_best(rows: Sequence[dict], task: str) -> str:
    """Pick the best candidate label by the validation primary metric."""
    metric = PRIMARY_METRIC[task]
    if metric == "rmse":
        return min(rows, key=lambda r: _primary(r["val"], metric))["label"]
    return max(rows, key=lambda r: _primary(r["val"], metric))["label"]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_predicted_vs_actual(y_true, y_pred, *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color="#2a6ebb", edgecolors="none")
    lo = float(np.nanmin([y_true.min(), y_pred.min()]))
    hi = float(np.nanmax([y_true.max(), y_pred.max()]))
    ax.plot([lo, hi], [lo, hi], color="#d1495b", linewidth=1.2, label="ideal (y = x)")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residuals(y_true, y_pred, *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    axes[0].scatter(y_pred, residuals, s=6, alpha=0.25, color="#2a6ebb", edgecolors="none")
    axes[0].axhline(0.0, color="#d1495b", linewidth=1.2)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual (actual - predicted)")
    axes[0].set_title("Residuals vs predicted")
    axes[1].hist(residuals[np.isfinite(residuals)], bins=50, color="#6c9bd1")
    axes[1].axvline(0.0, color="#d1495b", linewidth=1.2)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual distribution")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion(cm, names: Sequence[str], *, title: str, path: Path | str) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    threshold = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j, i, f"{int(cm[i, j]):,}", ha="center", va="center",
                color="white" if cm[i, j] > threshold else "#1f2933", fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_candidate_comparison(
    rows: Sequence[dict], task: str, *, metric: str, path: Path | str, selected: str
) -> Path:
    plt = _mpl()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["label"] for r in rows]
    val = [float(r["val"][metric]) for r in rows]
    test = [float(r["test"][metric]) for r in rows]
    x = np.arange(len(labels))
    width = 0.4
    fig, ax = plt.subplots(figsize=(max(8.0, 1.3 * len(labels)), 5.0))
    ax.bar(x - width / 2, val, width, label="Validation", color="#2a6ebb")
    ax.bar(x + width / 2, test, width, label="Test", color="#8fb8e0")
    for i, label in enumerate(labels):
        if label == selected:
            ax.text(i, max(val[i], test[i]), " \u2605", ha="center", va="bottom", color="#d1495b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{task}: candidate comparison ({metric}) \u2014 star = selected on validation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_final_models(selected: Dict[str, dict], models_dir: Path | str = FINAL_MODELS_DIR) -> Dict[str, str]:
    """Persist the selected classical pipeline for each task + a manifest."""
    models_dir = Path(models_dir)
    written: Dict[str, str] = {}
    artifacts: Dict[str, str] = {}
    for task, entry in selected.items():
        task_dir = models_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        path = task_dir / "selected.joblib"
        joblib.dump(entry["pipeline"], path, compress=3)
        written[task] = str(path)
        artifacts[task] = {"selected": str(path), "source": entry["path"]}

    manifest = {
        "phase": 9,
        "selection_metric": PRIMARY_METRIC,
        "selected": {
            task: {
                "label": entry["label"],
                "phase": entry["phase"],
                "source": entry["path"],
                "val": entry["val"],
                "test": entry["test"],
            }
            for task, entry in selected.items()
        },
        "artifacts": artifacts,
    }
    (models_dir / "manifest.json").write_text(
        json.dumps(evaluate.round_floats(manifest), indent=2, default=str), encoding="utf-8"
    )
    written["manifest"] = str(models_dir / "manifest.json")
    return written


# ---------------------------------------------------------------------------
# Reporting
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


def build_report_markdown(payload: dict) -> str:
    """Compose the Phase 9 final-classical-evaluation report."""
    split = payload["split"]
    tasks = payload["tasks"]
    span = split["time_span"]

    split_rows = [
        ("Train", "70%", split["n_timestamps_by_split"]["train"], split["rows_by_split"]["train"],
         span["train"][0], span["train"][1]),
        ("Validation", "15%", split["n_timestamps_by_split"]["val"], split["rows_by_split"]["val"],
         span["val"][0], span["val"][1]),
        ("Test", "15%", split["n_timestamps_by_split"]["test"], split["rows_by_split"]["test"],
         span["test"][0], span["test"][1]),
    ]

    candidate_rows = []
    for task in ALL_TASKS:
        for r in tasks[task]["rows"]:
            candidate_rows.append((task, r["label"], f"Phase {r['phase']}", Path(r["path"]).name))

    sections = []
    for idx, task in enumerate(ALL_TASKS, start=1):
        r = tasks[task]
        is_clf = r["kind"] == "classification"
        metric = r["primary_metric"]

        val_rows = []
        for row in r["rows"]:
            mv = row["val"]
            mark = " **(selected)**" if row["label"] == r["selected"] else ""
            if is_clf:
                val_rows.append((row["label"] + mark, _fmt(mv["accuracy"]), _fmt(mv["precision_macro"]),
                                 _fmt(mv["recall_macro"]), _fmt(mv["f1_macro"]), _fmt(mv["f1_weighted"])))
            else:
                val_rows.append((row["label"] + mark, _fmt(mv["mae"]), _fmt(mv["rmse"]),
                                 _fmt(mv["r2"]), _fmt(mv["mape"])))
        val_header = (["Candidate", "Accuracy", "P(macro)", "R(macro)", "F1(macro)", "F1(weighted)"]
                      if is_clf else ["Candidate", "MAE", "RMSE", "R2", "MAPE"])

        sel = next(row for row in r["rows"] if row["label"] == r["selected"])
        tst = sel["test"]
        if is_clf:
            sel_rows = [
                ("Accuracy", _fmt(tst["accuracy"])),
                ("Precision (macro)", _fmt(tst["precision_macro"])),
                ("Recall (macro)", _fmt(tst["recall_macro"])),
                ("F1 (macro)", _fmt(tst["f1_macro"])),
                ("F1 (weighted)", _fmt(tst["f1_weighted"])),
                ("Test rows", f"{tst['n']:,}"),
            ]
        else:
            sel_rows = [
                ("MAE", _fmt(tst["mae"])),
                ("RMSE", _fmt(tst["rmse"])),
                ("R2", _fmt(tst["r2"])),
                ("MAPE", _fmt(tst["mape"])),
                ("MAPE rows evaluated", f"{tst['mape_n_evaluated']:,}"),
                ("MAPE zero rows excluded", f"{tst['mape_n_zero_excluded']:,}"),
                ("Test rows", f"{tst['n']:,}"),
            ]
        sel_table = _table(sel_rows, ["Metric", "Value"])

        test_ref_rows = []
        for row in r["rows"]:
            mv = row["test"]
            mark = " **(selected)**" if row["label"] == r["selected"] else ""
            if is_clf:
                test_ref_rows.append((row["label"] + mark, _fmt(mv["accuracy"]),
                                      _fmt(mv["f1_macro"]), _fmt(mv["f1_weighted"])))
            else:
                test_ref_rows.append((row["label"] + mark, _fmt(mv["mae"]), _fmt(mv["rmse"]),
                                      _fmt(mv["r2"]), _fmt(mv["mape"])))
        test_ref_header = (["Candidate", "Accuracy", "F1(macro)", "F1(weighted)"] if is_clf
                           else ["Candidate", "MAE", "RMSE", "R2", "MAPE"])

        extra = ""
        if is_clf:
            cm = np.asarray(tst["confusion_matrix"])
            extra = f"""
**Confusion matrix (test; rows = actual, cols = predicted)** — order {list(ml_models.CONGESTION_ORDER)}:

```
{cm}
```

**Classification report (test):**

```
{tst['classification_report']}
```
"""

        sections.append(f"""### 5.{idx} {task} ({r['kind']} -> `{r['target']}`)

Selection metric: `{metric}` (validation). Candidates re-scored on the shared
validation split:

{_table(val_rows, val_header)}

**Selected model:** `{r['selected']}` (Phase {sel['phase']}).

**Final test-set metrics (test previously held out):**

{sel_table}
{extra}
**All candidates — test metrics (reference only; not used for selection):**

{_table(test_ref_rows, test_ref_header)}
""")

    selected_rows = []
    recommended_rows = []
    for task in ALL_TASKS:
        r = tasks[task]
        sel = next(row for row in r["rows"] if row["label"] == r["selected"])
        metric = r["primary_metric"]
        selected_rows.append((task, r["selected"], metric,
                              _fmt(sel["val"][metric]), _fmt(sel["test"][metric])))
        recommended_rows.append((task, r["selected"], r["saved_path"]))

    cong = tasks["congestion"]
    cong_sel = next(row for row in cong["rows"] if row["label"] == cong["selected"])

    figures = payload["figures"]
    fig_lines = "\n".join(f"- `{Path(p).name}` — {name}" for name, p in figures.items())

    return f"""# FlowCast — Phase 9: Final Classical ML Evaluation Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 9 — Final Classical ML Evaluation
**Input dataset:** `data/processed/flowcast_features.csv`
**Baseline (Phase 7):** `models/classical/`
**Optimized (Phase 8):** `models/optimized/`
**Evaluation module:** `src/final_eval.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset by re-scoring the
> saved candidate pipelines. No number is estimated or fabricated. Phase 7 and
> Phase 8 artifacts are loaded read-only and are **never modified**. No deep
> learning, no dashboard, no random train/test splitting and no test-data model
> selection are used.

---

## 1. Objective & method

1. **Review Phase 7 baselines** — the four saved baseline pipelines per task.
2. **Review Phase 8 optimized models** — the two saved optimized families per task.
3. **Compare all candidates** on the *same* validation split, using the same
   metric code as Phases 7/8.
4. **Select the best model per task by validation only.**
5. **Evaluate the selected models on the untouched chronological test split.**
6. Generate evaluation visualizations and save the final classical models.

## 2. Dataset & chronological split (unchanged from Phases 7–8)

{_table(split_rows, ["Split", "Share", "Timestamps", "Rows", "Start", "End"])}

The split is strictly chronological and by *timestamp* (every road segment at an
instant stays in one split), produced by the same `src.ml_models.time_split`
function as Phases 7 and 8, so boundaries are identical.

## 3. Candidate models

{_table(candidate_rows, ["Task", "Candidate", "Phase", "File"])}

Phase 8's `optimized.joblib` is the family already selected during optimization
(`xgboost` for all three tasks), so the two optimized families are used directly
to avoid a duplicate row.

## 4. Selection rule

The best model per task is chosen by the **validation** primary metric:
`rmse` (lower is better) for the regression tasks and `f1_macro` (higher is
better) for congestion. The test split is not consulted during selection.

## 5. Per-task results

{chr(10).join(sections)}
## 6. Final model per task

{_table(selected_rows, ["Task", "Selected", "Metric", "Val", "Test"])}

The congestion winner is `{cong['selected']}` (test macro-F1
{_fmt(cong_sel['test']['f1_macro'])}, accuracy {_fmt(cong_sel['test']['accuracy'])}).

## 7. Visualizations

{fig_lines}

## 8. Saved artifacts

The selected classical pipeline per task is saved under `models/final/classical/`:

{_table(recommended_rows, ["Task", "Selected", "Path"])}

A `models/final/classical/manifest.json` records the selection metric, the chosen
model per task and its validation/test metrics. Phase 7 and Phase 8 artifacts are
left untouched.

## 9. Limitations & observations

1. **Validation-selected, test-reported.** Selection uses validation only; test
   metrics are reported for transparency and are not used to choose a model.
2. **Classical ceiling.** Recent-history lags dominate; tuning gives small gains
   over the Phase 7 baselines (see the Phase 8 report for the exact deltas).
3. **Congestion remains the hardest task** — rare Heavy/Severe classes and the
   ordinal adjacency of the scale keep macro-F1 well below accuracy.
4. **Horizon-agnostic.** These models predict the current-window target; the
   30/60/90/120-minute future targets are reserved for the prediction engine.
5. **Seasonal coverage** is Jan–May only.

## 10. Recommended models for Phase 10/11

- **Traffic volume:** `{tasks['traffic_volume']['selected']}`
- **Average speed:** `{tasks['avg_speed']['selected']}`
- **Congestion:** `{tasks['congestion']['selected']}`

These are persisted in `models/final/classical/` and are the classical
references that Phase 10 (deep learning) and Phase 11 (benchmarking) must beat
or match, evaluated on the same chronological test split.
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(
    features_path: Path | str | None = None,
    *,
    models_dir: Path | str = FINAL_MODELS_DIR,
    report_path: Path | str | None = None,
    figures_dir: Path | str = FIGURES_DIR,
) -> dict:
    """Compare all classical candidates, select, evaluate and report."""
    df = load_features(features_path)
    feature_cols = get_feature_columns(df)

    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")

    split = ml_models.time_split(df)

    fig_dir = Path(figures_dir)
    tasks: Dict[str, dict] = {}
    selected: Dict[str, dict] = {}
    figures: Dict[str, str] = {}

    for task in ALL_TASKS:
        candidates = load_candidates(task)
        result = evaluate_candidates(df, split, task, candidates, feature_cols)
        best_label = select_best(result["rows"], task)
        result["selected"] = best_label
        best = next(row for row in result["rows"] if row["label"] == best_label)
        pipelines_by_label = {c["label"]: c["pipeline"] for c in candidates}
        selected[task] = {
            "label": best_label, "phase": best["phase"], "path": best["path"],
            "pipeline": pipelines_by_label[best_label], "val": best["val"], "test": best["test"],
        }

        # --- figures ---
        metric = result["primary_metric"]
        figures[f"{task}_comparison"] = str(plot_candidate_comparison(
            result["rows"], task, metric=metric,
            path=fig_dir / f"{task}_model_comparison.png", selected=best_label,
        ))
        if result["kind"] == "classification":
            figures[f"{task}_confusion"] = str(plot_confusion(
                best["test"]["confusion_matrix"], list(ml_models.CONGESTION_ORDER),
                title=f"{task}: confusion matrix (test) — {best_label}",
                path=fig_dir / "congestion_confusion_matrix.png",
            ))
        else:
            # Recover the exact test labels used for metric computation.
            part = _partition(df, split, result["target"], task=task)
            mask = part["masks"]["test"]
            if task in CLASSIFICATION_TASKS:  # pragma: no cover - regression only here
                y_true = part["y"][mask].astype(int).to_numpy()
            else:
                y_true = pd.to_numeric(part["y"][mask], errors="coerce").to_numpy()
            pred = pipelines_by_label[best_label].predict(df[feature_cols][mask])
            figures[f"{task}_pred_vs_actual"] = str(plot_predicted_vs_actual(
                y_true, pred, title=f"{task}: predicted vs actual (test) — {best_label}",
                path=fig_dir / f"{task}_predicted_vs_actual.png",
            ))
            figures[f"{task}_residuals"] = str(plot_residuals(
                y_true, pred, title=f"{task}: residuals (test) — {best_label}",
                path=fig_dir / f"{task}_residuals.png",
            ))

        tasks[task] = result

    saved = save_final_models(selected, models_dir=models_dir)
    for task in ALL_TASKS:
        tasks[task]["saved_path"] = saved[task]

    payload = {
        "phase": 9,
        "n_records": int(len(df)),
        "n_features": len(feature_cols),
        "split": {
            "fractions": split["fractions"],
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "tasks": {t: _serialisable(r) for t, r in tasks.items()},
        "selected": {
            t: {"label": e["label"], "phase": e["phase"], "path": e["path"],
                "val": e["val"], "test": e["test"]}
            for t, e in selected.items()
        },
        "figures": figures,
        "artifacts": saved,
        "manifest": saved.get("manifest"),
    }

    resolved_report = Path(report_path) if report_path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(build_report_markdown(payload), encoding="utf-8")
    payload["report"] = str(resolved_report)

    return payload


def _serialisable(result: dict) -> dict:
    return {
        "task": result["task"],
        "kind": result["kind"],
        "target": result["target"],
        "primary_metric": result["primary_metric"],
        "partition": result["partition"],
        "selected": result["selected"],
        "saved_path": result.get("saved_path"),
        "rows": [
            {
                "label": r["label"], "phase": r["phase"], "path": r["path"],
                "val": r["val"], "test": r["test"],
                "test_predictions_finite": r["test_predictions_finite"],
            }
            for r in result["rows"]
        ],
    }


def main() -> None:
    """Run the full Phase 9 pipeline and print a concise summary."""
    payload = run()
    print(f"records={payload['n_records']:,}  features={payload['n_features']}")
    for task, r in payload["tasks"].items():
        metric = r["primary_metric"]
        sel = next(row for row in r["rows"] if row["label"] == r["selected"])
        print(f"[{task}] selected={r['selected']}  "
              f"val_{metric}={sel['val'][metric]:.4f}  test_{metric}={sel['test'][metric]:.4f}")
    print(f"report -> {payload['report']}")
    print(f"manifest -> {payload['manifest']}")


if __name__ == "__main__":
    main()
