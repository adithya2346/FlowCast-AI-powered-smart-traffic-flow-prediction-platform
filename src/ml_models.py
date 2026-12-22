"""FlowCast - Phase 7: classical machine-learning baseline models.

Trains four baseline regressors (traffic volume, average speed) and four
baseline classifiers (congestion level) on the Phase 5 engineered dataset,
using a strictly chronological train/validation/test split.

Design guarantees
-----------------
* **No leakage** - the feature matrix is exactly ``features.FEATURE_COLUMNS``,
  which is disjoint from every target column; target-derived and future (lead)
  columns are never used as inputs.
* **Time-aware splitting** - rows are split by *timestamp* (70/15/15), so all
  road segments at a given timestamp stay in the same split and no future
  observation is used to predict the past.
* **Training-fitted preprocessing only** - imputation/scaling live inside a
  scikit-learn ``Pipeline`` and are therefore fitted on the training split only.
* **Test set untouched** until the best validation model per task is selected.

Scope boundaries (Phase 7): no deep learning, no extensive hyper-parameter
tuning, no dashboard, no modification of any dataset.

Typical use::

    from src.ml_models import run

    summary = run()          # trains, evaluates, saves models, writes report
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

# Allow ``python src/ml_models.py`` as well as ``python -m src.ml_models``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_FILENAME: str = "flowcast_features.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models" / "classical"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORT_FILENAME: str = "classical_ml_baseline_report.md"

RANDOM_SEED: int = 42
SPLIT_FRACTIONS: Tuple[float, float, float] = (0.70, 0.15, 0.15)

# Congestion label vocabulary and deterministic integer encoding.
CONGESTION_ORDER: Tuple[str, ...] = ("Free-flow", "Moderate", "Heavy", "Severe")
CONGESTION_LABELS: Tuple[int, ...] = tuple(range(len(CONGESTION_ORDER)))
CONGESTION_LABEL_MAP: Dict[str, int] = {name: i for i, name in enumerate(CONGESTION_ORDER)}

REGRESSION_TASKS: Dict[str, str] = {
    "traffic_volume": "target_traffic_volume",
    "avg_speed": "target_avg_speed",
}
CLASSIFICATION_TASKS: Dict[str, str] = {
    "congestion": "target_congestion_level",
}

# Primary metric used to select the best validation model per task.
PRIMARY_METRIC: Dict[str, str] = {
    "traffic_volume": "rmse",   # lower is better
    "avg_speed": "rmse",        # lower is better
    "congestion": "f1_macro",   # higher is better
}


# ---------------------------------------------------------------------------
# Model specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """A baseline model plus how it should be wrapped/fit.

    ``scale`` - standardise features after imputation (needed for linear models).
    ``balanced_weight`` - pass ``compute_sample_weight('balanced', y)`` at fit
    time (used for XGBoost, which has no ``class_weight`` argument).
    """

    name: str
    factory: Callable[[], object]
    scale: bool = False
    balanced_weight: bool = False


def regression_model_specs() -> List[ModelSpec]:
    """The four regression baselines (fixed, non-tuned defaults)."""
    return [
        ModelSpec("dummy_regressor", lambda: DummyRegressor(strategy="mean")),
        ModelSpec("linear_regression", lambda: LinearRegression(), scale=True),
        ModelSpec(
            "random_forest",
            lambda: RandomForestRegressor(
                n_estimators=100, max_depth=12, min_samples_leaf=15,
                random_state=RANDOM_SEED, n_jobs=-1,
            ),
        ),
        ModelSpec(
            "xgboost",
            lambda: XGBRegressor(
                n_estimators=300, learning_rate=0.1, max_depth=6,
                subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                random_state=RANDOM_SEED, n_jobs=-1,
            ),
        ),
    ]


def classification_model_specs() -> List[ModelSpec]:
    """The four classification baselines (fixed, non-tuned defaults)."""
    return [
        ModelSpec("dummy_classifier", lambda: DummyClassifier(strategy="most_frequent")),
        ModelSpec(
            "logistic_regression",
            lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
            scale=True,
        ),
        ModelSpec(
            "random_forest",
            lambda: RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=15,
                class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
            ),
        ),
        ModelSpec(
            "xgboost",
            lambda: XGBClassifier(
                n_estimators=300, learning_rate=0.1, max_depth=6,
                subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                random_state=RANDOM_SEED, n_jobs=-1,
            ),
            balanced_weight=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Loading & feature selection
# ---------------------------------------------------------------------------
def load_features(path: Path | str | None = None) -> pd.DataFrame:
    """Load the Phase 5 engineered dataset (read-only)."""
    resolved = Path(path) if path is not None else PROCESSED_DIR / FEATURES_FILENAME
    if not resolved.is_file():
        raise FileNotFoundError(f"Engineered dataset not found: {resolved}.")
    return pd.read_csv(resolved, low_memory=False)


def get_feature_columns(df: pd.DataFrame | None = None) -> List[str]:
    """Return the ordered model input features (leak-free feature contract)."""
    cols = list(feature_contract.FEATURE_COLUMNS)
    if df is not None:
        cols = [c for c in cols if c in df.columns]
    return cols


def feature_selection_report(df: pd.DataFrame) -> dict:
    """Document which columns are used as inputs and which are excluded."""
    feature_cols = get_feature_columns(df)
    excluded = {
        name: reason
        for name, reason in feature_contract.EXCLUDED_FEATURES.items()
        if name in df.columns
    }
    overlap = sorted(set(feature_cols) & set(feature_contract.TARGET_COLUMNS))
    return {
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "n_targets_excluded": len(feature_contract.TARGET_COLUMNS),
        "excluded_columns": excluded,
        "feature_target_overlap": overlap,
    }


# ---------------------------------------------------------------------------
# Time-aware splitting
# ---------------------------------------------------------------------------
def time_split(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    fractions: Sequence[float] = SPLIT_FRACTIONS,
) -> dict:
    """Chronological 70/15/15 split by unique timestamp.

    All rows sharing a timestamp go to the same split (so every road segment at
    that instant is together), which prevents both row-level and segment-level
    temporal leakage.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")

    ts = pd.to_datetime(df[timestamp_col])
    unique = np.sort(ts.unique())
    n = len(unique)

    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    # The test split absorbs the rounding remainder so every timestamp is used.
    bounds = np.array([0, n_train, n_train + n_val, n], dtype=int)

    train_ts = unique[bounds[0]:bounds[1]]
    val_ts = unique[bounds[1]:bounds[2]]
    test_ts = unique[bounds[2]:bounds[3]]

    masks = {
        "train": ts.isin(train_ts).to_numpy(),
        "val": ts.isin(val_ts).to_numpy(),
        "test": ts.isin(test_ts).to_numpy(),
    }

    def _span(arr: np.ndarray) -> Optional[List[str]]:
        if len(arr) == 0:
            return None
        return [str(pd.Timestamp(arr[0])), str(pd.Timestamp(arr[-1]))]

    return {
        "fractions": list(fractions),
        "n_timestamps": int(n),
        "n_timestamps_by_split": {
            "train": int(len(train_ts)), "val": int(len(val_ts)), "test": int(len(test_ts)),
        },
        "time_span": {
            "train": _span(train_ts), "val": _span(val_ts), "test": _span(test_ts),
        },
        "rows_by_split": {k: int(v.sum()) for k, v in masks.items()},
        "masks": masks,
    }


# ---------------------------------------------------------------------------
# Pipeline construction & fitting
# ---------------------------------------------------------------------------
def build_pipeline(spec: ModelSpec) -> Pipeline:
    """Imputation (+ optional scaling) and the estimator, as one pipeline."""
    steps: List[Tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if spec.scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", spec.factory()))
    return Pipeline(steps)


def _fit_pipeline(pipeline: Pipeline, X: pd.DataFrame, y, *, balanced: bool) -> Pipeline:
    if balanced:
        weights = compute_sample_weight("balanced", y)
        pipeline.fit(X, y, model__sample_weight=weights)
    else:
        pipeline.fit(X, y)
    return pipeline


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------
def _partition(df: pd.DataFrame, split: dict, target_col: str) -> dict:
    """Split ``df`` into train/val/test for one target, dropping missing targets."""
    y = pd.to_numeric(df[target_col], errors="coerce") if target_col != "target_congestion_level" \
        else df[target_col]
    valid = pd.Series(y).notna().to_numpy()

    parts: Dict[str, np.ndarray] = {
        name: split["masks"][name] & valid for name in ("train", "val", "test")
    }
    return {
        "valid_total": int(valid.sum()),
        "dropped_missing_target": int((~valid).sum()),
        "rows": {k: int(v.sum()) for k, v in parts.items()},
        "masks": parts,
    }


def run_regression_task(
    df: pd.DataFrame, split: dict, task_key: str, target_col: str, feature_cols: List[str]
) -> dict:
    """Train and validate every regression baseline for one target."""
    parts = _partition(df, split, target_col)
    X = df[feature_cols]
    y = pd.to_numeric(df[target_col], errors="coerce")

    m = parts["masks"]
    X_tr, y_tr = X[m["train"]], y[m["train"]].to_numpy()
    X_va, y_va = X[m["val"]], y[m["val"]].to_numpy()

    models: Dict[str, dict] = {}
    for spec in regression_model_specs():
        pipeline = build_pipeline(spec)
        _fit_pipeline(pipeline, X_tr, y_tr, balanced=False)
        val_pred = pipeline.predict(X_va)
        metrics = evaluate.regression_metrics(y_va, val_pred)
        models[spec.name] = {"pipeline": pipeline, "val": metrics}

    best_name = min(models, key=lambda n: models[n]["val"]["rmse"])
    return {
        "task": task_key,
        "kind": "regression",
        "target": target_col,
        "partition": parts,
        "masks": m,
        "X_test": X[m["test"]], "y_test": y[m["test"]].to_numpy(),
        "models": models,
        "best_model": best_name,
        "primary_metric": PRIMARY_METRIC[task_key],
    }


def run_classification_task(
    df: pd.DataFrame, split: dict, task_key: str, target_col: str, feature_cols: List[str]
) -> dict:
    """Train and validate every classification baseline (labelled rows only)."""
    y_encoded = df[target_col].map(CONGESTION_LABEL_MAP)
    parts = _partition(df.assign(**{target_col: y_encoded}), split, target_col)

    X = df[feature_cols]
    m = parts["masks"]
    X_tr, y_tr = X[m["train"]], y_encoded[m["train"]].astype(int).to_numpy()
    X_va, y_va = X[m["val"]], y_encoded[m["val"]].astype(int).to_numpy()

    models: Dict[str, dict] = {}
    for spec in classification_model_specs():
        pipeline = build_pipeline(spec)
        _fit_pipeline(pipeline, X_tr, y_tr, balanced=spec.balanced_weight)
        val_pred = pipeline.predict(X_va)
        metrics = evaluate.classification_metrics(
            y_va, val_pred, labels=CONGESTION_LABELS, target_names=CONGESTION_ORDER
        )
        models[spec.name] = {"pipeline": pipeline, "val": metrics}

    best_name = max(models, key=lambda n: models[n]["val"]["f1_macro"])
    return {
        "task": task_key,
        "kind": "classification",
        "target": target_col,
        "partition": parts,
        "masks": m,
        "X_test": X[m["test"]], "y_test": y_encoded[m["test"]].astype(int).to_numpy(),
        "models": models,
        "best_model": best_name,
        "primary_metric": PRIMARY_METRIC[task_key],
    }


def evaluate_selected_on_test(result: dict) -> dict:
    """Evaluate the selected best model on the (previously untouched) test set."""
    best = result["models"][result["best_model"]]
    pipeline = best["pipeline"]
    pred = pipeline.predict(result["X_test"])

    if result["kind"] == "regression":
        metrics = evaluate.regression_metrics(result["y_test"], pred)
    else:
        metrics = evaluate.classification_metrics(
            result["y_test"], pred, labels=CONGESTION_LABELS, target_names=CONGESTION_ORDER
        )
    finite = bool(np.isfinite(np.asarray(pred, dtype=float)).all())
    return {"test": metrics, "test_predictions_finite": finite, "n_test": int(len(pred))}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_task_models(result: dict, models_dir: Path | str = MODELS_DIR) -> Dict[str, str]:
    """Persist every trained pipeline for a task under ``models_dir/<task>/``."""
    task_dir = Path(models_dir) / result["task"]
    task_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    for name, entry in result["models"].items():
        path = task_dir / f"{name}.joblib"
        joblib.dump(entry["pipeline"], path, compress=3)
        written[name] = str(path)
    return written


def save_manifest(payload: dict, models_dir: Path | str = MODELS_DIR) -> Path:
    """Write the run manifest (features, split, best models, metrics)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / "manifest.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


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
    """Compose the Phase 7 baseline report from a run payload."""
    split = payload["split"]
    fs = payload["feature_selection"]
    results: Dict[str, dict] = payload["results"]

    span = split["time_span"]
    split_rows = [
        ("Train", "70%", split["n_timestamps_by_split"]["train"], split["rows_by_split"]["train"],
         span["train"][0] if span["train"] else "n/a", span["train"][1] if span["train"] else "n/a"),
        ("Validation", "15%", split["n_timestamps_by_split"]["val"], split["rows_by_split"]["val"],
         span["val"][0] if span["val"] else "n/a", span["val"][1] if span["val"] else "n/a"),
        ("Test", "15%", split["n_timestamps_by_split"]["test"], split["rows_by_split"]["test"],
         span["test"][0] if span["test"] else "n/a", span["test"][1] if span["test"] else "n/a"),
    ]

    def _reg_table(result: dict) -> str:
        rows = []
        for name, mm in result["val_metrics"].items():
            star = " **(best)**" if name == result["best_model"] else ""
            rows.append((name + star, mm["n"], _fmt(mm["mae"]), _fmt(mm["rmse"]),
                         _fmt(mm["r2"]), _fmt(mm["mape"])))
        return _table(rows, ["Model", "n", "MAE", "RMSE", "R2", "MAPE"])

    def _clf_table(result: dict) -> str:
        rows = []
        for name, mm in result["val_metrics"].items():
            star = " **(best)**" if name == result["best_model"] else ""
            rows.append((name + star, mm["n"], _fmt(mm["accuracy"]), _fmt(mm["precision_macro"]),
                         _fmt(mm["recall_macro"]), _fmt(mm["f1_macro"]), _fmt(mm["f1_weighted"])))
        return _table(rows, ["Model", "n", "Accuracy", "Precision(macro)",
                             "Recall(macro)", "F1(macro)", "F1(weighted)"])

    # --- per-task sections ---
    reg_sections, clf_sections = [], []
    for key in ("traffic_volume", "avg_speed"):
        r = results[key]
        tp = r["test_eval"]["test"]
        reg_sections.append(f"""### 4.{1 if key == 'traffic_volume' else 2} {key} (regression -> `{r['target']}`)

Validation metrics (used for model comparison):

{_reg_table(r)}

**Selected model:** `{r['best_model']}` (lowest validation RMSE).

**Test-set metrics for the selected model** (test previously held out):

{_table([("MAE", _fmt(tp['mae'])), ("RMSE", _fmt(tp['rmse'])), ("R2", _fmt(tp['r2'])),
         ("MAPE", _fmt(tp['mape'])), ("MAPE rows evaluated", f"{tp['mape_n_evaluated']:,}"),
         ("MAPE zero rows excluded", f"{tp['mape_n_zero_excluded']:,}")], ["Metric", "Value"])}
""")

    r = results["congestion"]
    tp = r["test_eval"]["test"]
    clf_sections.append(f"""### 4.3 congestion (classification -> `{r['target']}`)

Validation metrics (labelled rows only; integer-encoded classes):

{_clf_table(r)}

**Selected model:** `{r['best_model']}` (highest validation macro F1).

**Test-set metrics for the selected model** (test previously held out):

{_table([("Accuracy", _fmt(tp['accuracy'])), ("Precision (macro)", _fmt(tp['precision_macro'])),
         ("Recall (macro)", _fmt(tp['recall_macro'])), ("F1 (macro)", _fmt(tp['f1_macro'])),
         ("F1 (weighted)", _fmt(tp['f1_weighted']))], ["Metric", "Value"])}

**Confusion matrix (rows = actual, cols = predicted)** — order {list(CONGESTION_ORDER)}:

```
{np.array(tp['confusion_matrix'])}
```

**Classification report:**

```
{tp['classification_report']}
```
""")

    best_rows = []
    for key, r in results.items():
        metric = r["primary_metric"]
        best_rows.append((key, r["best_model"], metric,
                          _fmt(r["val_metrics"][r["best_model"]][metric])))

    artifacts = payload["artifacts"]
    artifact_lines = []
    for task, mapping in artifacts.items():
        for name, path in mapping.items():
            artifact_lines.append(f"- `{path}`")

    return f"""# FlowCast — Phase 7: Classical ML Baseline Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 7 — Classical Machine Learning Baseline Models
**Input dataset:** `data/processed/flowcast_features.csv`
**Training module:** `src/ml_models.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset. No number is
> estimated or fabricated. The input dataset is opened read-only and is never
> modified. No deep-learning model, dashboard or hyper-parameter search is used.

---

## 1. Dataset preparation

| Property | Value |
|----------|------:|
| Records loaded | {payload['n_records']:,} |
| Input features | {fs['n_features']} |
| Distinct timestamps | {split['n_timestamps']:,} |
| Cross-validation | none (chronological hold-out) |
| Split fractions | {split['fractions']} |

Feature matrices contain only the leak-free feature contract columns. Missing
feature values are handled by a **median `SimpleImputer` fitted on the training
split only** (it lives inside each model's `Pipeline`, so it never sees
validation or test data). Rows whose *target* is missing are dropped for that
task only — never imputed.

Per-task usable rows (target present):

{_table([(key, r['partition']['valid_total'], r['partition']['rows']['train'],
          r['partition']['rows']['val'], r['partition']['rows']['test'])
         for key, r in results.items()],
        ["Task", "Labelled rows", "Train", "Val", "Test"])}

## 2. Feature selection

* **Used as inputs ({fs['n_features']}):** time/cyclical encodings, lag features
  (`*_lag_1..4`), shifted rolling means, weather variables + one-hot flags,
  calendar flags and static segment attributes.
* **Excluded (target or leakage):** all 12 target columns plus raw identifiers
  and present-window measurements (see `src/features.py`).
* **Feature/target overlap:** {fs['feature_target_overlap'] or 'none'} (asserted empty).

Selected excluded columns (non-exhaustive):

{_table([(name, reason) for name, reason in list(fs['excluded_columns'].items())[:12]],
        ["Column", "Reason"])}

## 3. Time split boundaries

{_table(split_rows, ["Split", "Share", "Timestamps", "Rows", "Start", "End"])}

The split is **strictly chronological and by timestamp**: every road segment at a
given timestamp falls in the same split, so no future observation is used to
predict the past. The test split is **held out** until the best validation model
per task is chosen.

## 4. Models trained & evaluation

Fixed, non-tuned baseline hyper-parameters are used (documented in
`src/ml_models.py`). Class imbalance is handled with `class_weight="balanced"`
for Logistic Regression / Random Forest and balanced sample weights for XGBoost.

{chr(10).join(reg_sections)}

{chr(10).join(clf_sections)}

## 5. Model comparison — best validation model per task

{_table(best_rows, ["Task", "Selected model", "Primary metric", "Validation value"])}

## 6. Saved artifacts

Every trained baseline pipeline (preprocessing + estimator) is saved with
`joblib` under `models/classical/<task>/`:

{chr(10).join(artifact_lines)}

A `models/classical/manifest.json` records the split boundaries, feature list,
selected models and their validation metrics.

## 7. Limitations & observations

1. **Autocorrelation dominates.** Volume/speed are highly predictable from their
   own recent history; simple lag features already make the linear model strong,
   so the baselines are a demanding reference for later models.
2. **Horizon-agnostic.** These baselines predict the *current* window target.
   The 30/60/90/120-minute future targets are reserved for later phases.
3. **Congestion imbalance.** The 4-class target is imbalanced
   (Free-flow dominates); macro F1 is therefore the selection metric and
   naive accuracy is misleading.
4. **Unlabelled congestion rows are excluded**, never imputed.
5. **No deep learning / no tuning** by design — performance reflects a
   deliberately simple baseline, not an optimised ceiling.
6. **Seasonal coverage** is Jan–May only, so the model has not seen a full
   annual cycle.
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(
    features_path: Path | str | None = None,
    *,
    models_dir: Path | str = MODELS_DIR,
    report_path: Path | str | None = None,
) -> dict:
    """Train, evaluate, save and report all Phase 7 baseline models."""
    df = load_features(features_path)
    feature_cols = get_feature_columns(df)
    fs = feature_selection_report(df)

    # Fail fast on any leakage.
    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")

    split = time_split(df)

    results: Dict[str, dict] = {}
    for key, target in REGRESSION_TASKS.items():
        results[key] = run_regression_task(df, split, key, target, feature_cols)
    for key, target in CLASSIFICATION_TASKS.items():
        results[key] = run_classification_task(df, split, key, target, feature_cols)

    # Select on validation, then evaluate the selected model on the test set.
    artifacts: Dict[str, Dict[str, str]] = {}
    for key, result in results.items():
        result["test_eval"] = evaluate_selected_on_test(result)
        artifacts[key] = save_task_models(result, models_dir=models_dir)

    payload = {
        "n_records": int(len(df)),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "feature_selection": {
            "feature_columns": fs["feature_columns"],
            "n_features": fs["n_features"],
            "n_targets_excluded": fs["n_targets_excluded"],
            "excluded_columns": fs["excluded_columns"],
            "feature_target_overlap": fs["feature_target_overlap"],
        },
        "split": {
            "fractions": split["fractions"],
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "results": {
            key: {
                "task": r["task"],
                "kind": r["kind"],
                "target": r["target"],
                "partition": r["partition"],
                "best_model": r["best_model"],
                "primary_metric": r["primary_metric"],
                "val_metrics": {n: e["val"] for n, e in r["models"].items()},
                "test_eval": r["test_eval"],
            }
            for key, r in results.items()
        },
        "artifacts": artifacts,
        "congestion_labels": list(CONGESTION_ORDER),
    }

    manifest_path = save_manifest(evaluate.round_floats(payload), models_dir=models_dir)
    payload["manifest"] = str(manifest_path)

    resolved_report = Path(report_path) if report_path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(build_report_markdown(payload), encoding="utf-8")
    payload["report"] = str(resolved_report)

    # Keep the fitted pipelines out of the returned JSON-serialisable payload.
    payload["fitted_results"] = results
    return payload


def main() -> None:
    """Run the full Phase 7 pipeline and print a concise summary."""
    payload = run()
    results = payload["results"]
    print(f"records={payload['n_records']:,}  features={payload['n_features']}")
    sp = payload["split"]
    print(f"timestamps: train={sp['n_timestamps_by_split']['train']} "
          f"val={sp['n_timestamps_by_split']['val']} test={sp['n_timestamps_by_split']['test']}")
    for key, r in results.items():
        metric = r["primary_metric"]
        best = r["best_model"]
        print(f"[{key}] best={best}  val_{metric}="
              f"{r['val_metrics'][best][metric]:.4f}  "
              f"test_n={r['test_eval']['n_test']:,}")
    print(f"report -> {payload['report']}")
    print(f"manifest -> {payload['manifest']}")


if __name__ == "__main__":
    main()
