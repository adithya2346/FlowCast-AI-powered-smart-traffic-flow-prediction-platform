"""FlowCast - Phase 8: classical ML model optimization.

Improves the Phase 7 baseline models for three tasks - traffic-volume
regression, average-speed regression and congestion classification - using
*controlled* hyper-parameter search and feature-importance analysis.

Design guarantees (Phase 8)
---------------------------
* **Phase 7 artifacts are never modified.** Models are written to
  ``models/optimized/`` and the report to
  ``reports/model_optimization_report.md``; ``models/classical/`` is read-only.
* **Identical chronological split.** The Phase 7 split function
  (:func:`src.ml_models.time_split`) is reused, so the 70/15/15 timestamp
  boundaries are byte-for-byte the same as Phase 7.
* **No leakage.** The feature matrix is exactly ``features.FEATURE_COLUMNS``
  (disjoint from every target). Tuning uses only the training split; the model
  is selected on the validation split; the test split is touched once, at the
  end, only for the final selected model.
* **Chronological CV.** :class:`TimestampGroupTimeSeriesSplit` builds
  expanding-window folds out of *contiguous timestamp blocks*, so every road
  segment at a given instant stays together and no future observation is ever
  used to fit or score an earlier fold.

Scope boundaries (Phase 8): no deep learning (no LSTM/GRU), no dashboard, no
random train/test splitting, no test-data tuning, no dataset modification.

Typical use::

    from src.optimize import run

    summary = run()   # tunes, compares, saves optimized models, writes report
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
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

# Allow ``python src/optimize.py`` as well as ``python -m src.optimize``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_FILENAME: str = "flowcast_features.csv"
BASELINE_MODELS_DIR: Path = PROJECT_ROOT / "models" / "classical"
OPTIMIZED_MODELS_DIR: Path = PROJECT_ROOT / "models" / "optimized"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
REPORT_FILENAME: str = "model_optimization_report.md"
FIGURES_DIR: Path = REPORTS_DIR / "figures" / "optimization"

RANDOM_SEED: int = 42

# Controlled search budget (deliberately modest - no exhaustive search).
# Larger budgets can only find an equal-or-better CV-best candidate, so the
# baseline-vs-optimized comparison stays fair as the budget grows.
DEFAULT_SEARCH_N_ITER: int = 20
DEFAULT_RF_N_ITER: int = 8
DEFAULT_CV_SPLITS: int = 3
PERMUTATION_REPEATS: int = 5
PERMUTATION_MAX_SAMPLES: int = 4000
TOP_K_FEATURES: int = 20
CONGESTION_ABLATION_TOP_K: int = 20

# Only these tasks are optimised (matches Phase 7 tasks).
REGRESSION_TASKS: Dict[str, str] = dict(ml_models.REGRESSION_TASKS)
CLASSIFICATION_TASKS: Dict[str, str] = dict(ml_models.CLASSIFICATION_TASKS)
ALL_TASKS: Tuple[str, ...] = tuple(REGRESSION_TASKS) + tuple(CLASSIFICATION_TASKS)
PRIMARY_METRIC: Dict[str, str] = dict(ml_models.PRIMARY_METRIC)

_IMPUTER_STEP = ("imputer", SimpleImputer(strategy="median"))


# ---------------------------------------------------------------------------
# Leak-free classifier that balances classes internally
# ---------------------------------------------------------------------------
class BalancedXGBClassifier(XGBClassifier):
    """``XGBClassifier`` that fits with balanced class sample weights.

    XGBoost has no ``class_weight`` argument, and computing sample weights
    outside the estimator breaks inside ``RandomizedSearchCV`` (each fold needs
    weights derived from *that* fold's labels). Computing them inside ``fit``
    keeps imbalance handling correct for every fold and for the final refit.
    """

    def fit(self, X, y, sample_weight=None, **kwargs):  # noqa: D401
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


# ---------------------------------------------------------------------------
# Chronological cross-validation
# ---------------------------------------------------------------------------
class TimestampGroupTimeSeriesSplit:
    """Expanding-window CV whose folds are contiguous *timestamp* blocks.

    Equivalent to ``TimeSeriesSplit`` but grouped by timestamp: a fold's
    validation timestamps are strictly later than its training timestamps, and
    all road segments sharing a timestamp always land in the same fold side, so
    neither future information nor segment information leaks across the split.
    """

    def __init__(self, n_splits: int = DEFAULT_CV_SPLITS) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        self.n_splits = int(n_splits)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: D401
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        if groups is None:
            raise ValueError("groups (the timestamp series) is required")
        ts = pd.to_datetime(pd.Series(np.asarray(groups)).reset_index(drop=True))
        unique = np.sort(ts.unique())
        if len(unique) < self.n_splits + 1:
            raise ValueError(
                f"need >= {self.n_splits + 1} distinct timestamps, got {len(unique)}"
            )
        blocks = np.array_split(unique, self.n_splits + 1)
        ts_arr = ts.to_numpy()
        for i in range(self.n_splits):
            train_ts = np.concatenate(blocks[: i + 1])
            val_ts = blocks[i + 1]
            train_idx = np.where(np.isin(ts_arr, train_ts))[0]
            val_idx = np.where(np.isin(ts_arr, val_ts))[0]
            yield train_idx, val_idx


def timestamp_folds(timestamps, *, n_splits: int = DEFAULT_CV_SPLITS) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Materialise :class:`TimestampGroupTimeSeriesSplit` as index arrays."""
    splitter = TimestampGroupTimeSeriesSplit(n_splits=n_splits)
    return list(splitter.split(groups=np.asarray(timestamps)))


# ---------------------------------------------------------------------------
# Search spaces (controlled, not exhaustive)
# ---------------------------------------------------------------------------
def xgboost_space() -> dict:
    """Shared XGBoost search space (regression & classification)."""
    return {
        "model__n_estimators": randint(200, 500),
        "model__max_depth": randint(4, 9),
        "model__learning_rate": loguniform(0.03, 0.2),
        "model__subsample": uniform(0.6, 0.4),        # [0.6, 1.0]
        "model__colsample_bytree": uniform(0.6, 0.4),  # [0.6, 1.0]
        "model__min_child_weight": randint(1, 8),
        "model__reg_lambda": loguniform(1e-2, 8.0),
        "model__reg_alpha": loguniform(1e-3, 4.0),
        "model__gamma": loguniform(1e-3, 4.0),
    }


def random_forest_space() -> dict:
    """Shared Random Forest search space (kept small to bound runtime/size)."""
    return {
        "model__n_estimators": randint(100, 180),
        "model__max_depth": [None, 10, 14, 18],
        "model__min_samples_leaf": randint(2, 12),
        "model__min_samples_split": randint(2, 12),
        "model__max_features": ["sqrt", 0.3],
    }


def build_pipeline(family: str, *, kind: str) -> Pipeline:
    """Imputation + estimator pipeline for a model family and task kind."""
    if family == "xgboost" and kind == "regression":
        estimator = XGBRegressor(tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1)
    elif family == "xgboost" and kind == "classification":
        estimator = BalancedXGBClassifier(tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1)
    elif family == "random_forest" and kind == "regression":
        estimator = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)
    elif family == "random_forest" and kind == "classification":
        estimator = RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
        )
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown family/kind: {family}/{kind}")
    return Pipeline([_IMPUTER_STEP, ("model", estimator)])


def search_space(family: str) -> dict:
    if family == "xgboost":
        return xgboost_space()
    if family == "random_forest":
        return random_forest_space()
    raise ValueError(f"unknown family: {family!r}")


# ---------------------------------------------------------------------------
# Loading, baseline review and partitioning
# ---------------------------------------------------------------------------
def load_features(path: Path | str | None = None) -> pd.DataFrame:
    """Load the Phase 5 engineered dataset (read-only)."""
    return ml_models.load_features(path)


def get_feature_columns(df: Optional[pd.DataFrame] = None) -> List[str]:
    return ml_models.get_feature_columns(df)


def review_baseline(manifest_path: Path | str | None = None) -> dict:
    """Load the Phase 7 manifest and extract the best baseline per task."""
    path = Path(manifest_path) if manifest_path is not None else BASELINE_MODELS_DIR / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 7 manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    review: Dict[str, dict] = {}
    for task, result in manifest["results"].items():
        best = result["best_model"]
        review[task] = {
            "model": best,
            "primary_metric": result["primary_metric"],
            "val": result["val_metrics"][best],
            "test": result["test_eval"]["test"],
            "test_n": result["test_eval"]["n_test"],
            "all_val_metrics": result["val_metrics"],
        }
    return review


def task_partition(df: pd.DataFrame, split: dict, target_col: str, *, task: str) -> dict:
    """Split ``df`` into train/val/test masks for one task's target.

    Rows whose target is missing are dropped for that task only and never
    imputed. Congestion labels are integer-encoded; unlabelled rows remain
    missing and are excluded.
    """
    if task in CLASSIFICATION_TASKS:
        y = df[target_col].map(ml_models.CONGESTION_LABEL_MAP)
    else:
        y = pd.to_numeric(df[target_col], errors="coerce")
    valid = pd.Series(y).notna().to_numpy()

    masks = {name: split["masks"][name] & valid for name in ("train", "val", "test")}
    return {
        "y": y,
        "masks": masks,
        "rows": {k: int(v.sum()) for k, v in masks.items()},
        "valid_total": int(valid.sum()),
    }


# ---------------------------------------------------------------------------
# Hyper-parameter search
# ---------------------------------------------------------------------------
def _scoring_for(task: str) -> str:
    return "f1_macro" if task in CLASSIFICATION_TASKS else "neg_root_mean_squared_error"


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one family's controlled search for one task."""

    family: str
    best_params: Dict[str, object]
    cv_score: float
    pipeline: Pipeline


def run_search(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_timestamps: Sequence,
    *,
    task: str,
    family: str,
    n_iter: int = DEFAULT_SEARCH_N_ITER,
    cv_splits: int = DEFAULT_CV_SPLITS,
    seed: int = RANDOM_SEED,
) -> SearchResult:
    """Run ``RandomizedSearchCV`` with chronological folds for one family."""
    kind = "classification" if task in CLASSIFICATION_TASKS else "regression"
    pipeline = build_pipeline(family, kind=kind)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space(family),
        n_iter=int(n_iter),
        scoring=_scoring_for(task),
        cv=TimestampGroupTimeSeriesSplit(n_splits=cv_splits),
        refit=True,
        random_state=seed,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train, groups=np.asarray(train_timestamps))

    clean_params = {
        k.replace("model__", ""): (v if not isinstance(v, np.generic) else v.item())
        for k, v in search.best_params_.items()
    }
    return SearchResult(
        family=family,
        best_params=clean_params,
        cv_score=float(search.best_score_),
        pipeline=search.best_estimator_,
    )


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def _evaluate_pipeline(pipeline: Pipeline, X, y, *, task: str) -> Dict[str, object]:
    pred = pipeline.predict(X)
    if task in CLASSIFICATION_TASKS:
        return evaluate.classification_metrics(
            np.asarray(y).astype(int), np.asarray(pred).astype(int),
            labels=list(ml_models.CONGESTION_LABELS),
            target_names=list(ml_models.CONGESTION_ORDER),
        )
    return evaluate.regression_metrics(y, pred)


def _primary_value(metrics: Dict[str, object], metric: str) -> float:
    value = metrics[metric]
    return float("inf") if value is None else float(value)


def choose_family(results: Dict[str, dict], task: str) -> str:
    """Pick the best family for a task by its primary validation metric."""
    metric = PRIMARY_METRIC[task]
    if metric == "rmse":
        return min(results, key=lambda f: _primary_value(results[f]["val_metrics"], metric))
    return max(results, key=lambda f: _primary_value(results[f]["val_metrics"], metric))


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def estimator_feature_importance(pipeline: Pipeline, feature_names: Sequence[str]) -> List[Tuple[str, float]]:
    """Built-in feature importance (XGBoost gain / Random Forest impurity).

    Returns ``(feature, importance)`` pairs sorted descending. Length always
    matches ``feature_names`` (unused features score 0).
    """
    model = pipeline.named_steps["model"]
    values = np.asarray(model.feature_importances_, dtype=float)
    if values.size != len(feature_names):
        raise ValueError(
            f"importance length {values.size} != n_features {len(feature_names)}"
        )
    pairs = list(zip(list(feature_names), values.tolist()))
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    return pairs


def permutation_importance_on_validation(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    task: str,
    n_repeats: int = PERMUTATION_REPEATS,
    max_samples: int = PERMUTATION_MAX_SAMPLES,
    seed: int = RANDOM_SEED,
) -> List[Tuple[str, float]]:
    """Permutation importance computed on the validation split only.

    The test split is never used for feature selection. Validation is capped to
    ``max_samples`` rows (deterministic subsample) purely to bound runtime.
    """
    y_val = np.asarray(y_val)
    if len(X_val) > max_samples:
        idx = np.sort(np.random.default_rng(seed).choice(len(X_val), size=max_samples, replace=False))
        X_sub = X_val.iloc[idx]
        y_sub = y_val[idx]
    else:
        X_sub, y_sub = X_val, y_val

    scoring = "f1_macro" if task in CLASSIFICATION_TASKS else "neg_root_mean_squared_error"
    result = permutation_importance(
        pipeline, X_sub, y_sub, scoring=scoring,
        n_repeats=n_repeats, random_state=seed, n_jobs=1,
    )
    pairs = list(zip(list(X_val.columns), result.importances_mean.tolist()))
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    return pairs


def plot_top_features(
    pairs: Sequence[Tuple[str, float]], *, title: str, path: Path | str, top_k: int = TOP_K_FEATURES
) -> Path:
    """Save a horizontal bar chart of the top-``k`` features."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = list(pairs)[:top_k]
    names = [p[0] for p in head][::-1]
    values = [float(p[1]) for p in head][::-1]

    fig, ax = plt.subplots(figsize=(8.0, max(3.0, 0.32 * len(names))))
    ax.barh(names, values, color="#2a6ebb")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Per-task optimization
# ---------------------------------------------------------------------------
def optimize_task(
    df: pd.DataFrame,
    split: dict,
    task: str,
    *,
    feature_cols: List[str],
    search_n_iter: int = DEFAULT_SEARCH_N_ITER,
    rf_n_iter: int = DEFAULT_RF_N_ITER,
    cv_splits: int = DEFAULT_CV_SPLITS,
    baseline: Optional[dict] = None,
) -> dict:
    """Tune XGBoost and a Random Forest alternative for one task."""
    target_col = REGRESSION_TASKS.get(task) or CLASSIFICATION_TASKS[task]
    part = task_partition(df, split, target_col, task=task)
    m = part["masks"]

    X = df[feature_cols]
    y = part["y"]
    if task in CLASSIFICATION_TASKS:
        y_train = y[m["train"]].astype(int).to_numpy()
        y_val = y[m["val"]].astype(int).to_numpy()
    else:
        y_train = pd.to_numeric(y[m["train"]], errors="coerce").to_numpy()
        y_val = pd.to_numeric(y[m["val"]], errors="coerce").to_numpy()

    X_train, X_val = X[m["train"]], X[m["val"]]
    train_ts = df.loc[m["train"], "timestamp"].to_numpy()

    families: Dict[str, dict] = {}
    for family, n_iter in (("xgboost", search_n_iter), ("random_forest", rf_n_iter)):
        sr = run_search(
            X_train, y_train, train_ts,
            task=task, family=family, n_iter=n_iter, cv_splits=cv_splits,
        )
        val_metrics = _evaluate_pipeline(sr.pipeline, X_val, y_val, task=task)
        families[family] = {
            "family": family,
            "best_params": sr.best_params,
            "cv_score": sr.cv_score,
            "pipeline": sr.pipeline,
            "val_metrics": val_metrics,
        }

    selected_family = choose_family(families, task)
    selected = families[selected_family]

    # Feature importance for the selected optimized model (validation only).
    builtin = estimator_feature_importance(selected["pipeline"], feature_cols)
    perm = permutation_importance_on_validation(
        selected["pipeline"], X_val, y_val, task=task
    )

    result = {
        "task": task,
        "kind": "classification" if task in CLASSIFICATION_TASKS else "regression",
        "target": target_col,
        "primary_metric": PRIMARY_METRIC[task],
        "partition": part["rows"],
        "families": families,
        "selected_family": selected_family,
        "selected_pipeline": selected["pipeline"],
        "selected_val_metrics": selected["val_metrics"],
        "selected_best_params": selected["best_params"],
        "selected_cv_score": selected["cv_score"],
        "builtin_importance": builtin,
        "permutation_importance": perm,
        "X_test": X[m["test"]],
        "y_test": (y[m["test"]].astype(int).to_numpy() if task in CLASSIFICATION_TASKS
                   else pd.to_numeric(y[m["test"]], errors="coerce").to_numpy()),
        "baseline": baseline,
    }
    return result


def evaluate_selected_on_test(result: dict) -> dict:
    """Evaluate the selected optimized pipeline on the held-out test split."""
    pred = result["selected_pipeline"].predict(result["X_test"])
    if result["kind"] == "classification":
        metrics = evaluate.classification_metrics(
            result["y_test"], np.asarray(pred).astype(int),
            labels=list(ml_models.CONGESTION_LABELS),
            target_names=list(ml_models.CONGESTION_ORDER),
        )
    else:
        metrics = evaluate.regression_metrics(result["y_test"], pred)
    finite = bool(np.isfinite(np.asarray(pred, dtype=float)).all())
    return {"test": metrics, "test_predictions_finite": finite, "n_test": int(len(pred))}


# ---------------------------------------------------------------------------
# Congestion-specific ablation (spec item 4)
# ---------------------------------------------------------------------------
def congestion_ablation(
    df: pd.DataFrame,
    split: dict,
    *,
    feature_cols: List[str],
    base_params: Dict[str, object],
    seed: int = RANDOM_SEED,
    top_k: int = CONGESTION_ABLATION_TOP_K,
) -> List[dict]:
    """Train-only ablation isolating *weighting* and *feature selection*.

    Every variant shares ``base_params`` and is fit on the **training split
    only** and scored on the **validation split only** (the test split is never
    touched). Four variants are compared:

    * ``unweighted`` - no imbalance handling;
    * ``balanced_weights`` - ``balanced`` sample weights applied inside ``fit``;
    * ``random_forest_class_weight_balanced`` - Random-Forest reference that
      uses ``class_weight='balanced'``;
    * ``balanced_topK_features`` - balanced weights restricted to the top-K
      features ranked on the training split (feature selection).

    No row is duplicated or synthesised, so no oversampling can cross a
    timestamp boundary.
    """
    target_col = CLASSIFICATION_TASKS["congestion"]
    part = task_partition(df, split, target_col, task="congestion")
    m = part["masks"]
    y = part["y"]
    X = df[feature_cols]

    y_tr = y[m["train"]].astype(int).to_numpy()
    y_va = y[m["val"]].astype(int).to_numpy()
    X_tr, X_va = X[m["train"]], X[m["val"]]

    params = dict(base_params)
    params.update({"tree_method": "hist", "random_state": seed, "n_jobs": -1})

    def _fit_xgb(cols: List[str], weighted: bool) -> Pipeline:
        pipe = Pipeline([_IMPUTER_STEP, ("model", XGBClassifier(**params))])
        if weighted:
            sw = compute_sample_weight("balanced", y_tr)
            pipe.fit(X_tr[cols], y_tr, model__sample_weight=sw)
        else:
            pipe.fit(X_tr[cols], y_tr)
        return pipe

    def _score(pipe: Pipeline, cols: List[str]) -> Dict[str, float]:
        metrics = _evaluate_pipeline(pipe, X_va[cols], y_va, task="congestion")
        return {"f1_macro": float(metrics["f1_macro"]), "accuracy": float(metrics["accuracy"])}

    variants: List[dict] = []

    # 1) weighting effect, all features held fixed.
    for weighted, label in ((False, "unweighted"), (True, "balanced_weights")):
        pipe = _fit_xgb(feature_cols, weighted)
        variants.append({
            "variant": label, "n_features": len(feature_cols), "weighted": weighted,
            **_score(pipe, feature_cols),
        })

    # 2) Random-Forest reference with class_weight="balanced".
    rf = Pipeline([
        _IMPUTER_STEP,
        ("model", RandomForestClassifier(
            class_weight="balanced", n_estimators=140, min_samples_leaf=4,
            random_state=seed, n_jobs=-1)),
    ])
    rf.fit(X_tr, y_tr)
    variants.append({
        "variant": "random_forest_class_weight_balanced",
        "n_features": len(feature_cols), "weighted": True, **_score(rf, feature_cols),
    })

    # 3) Feature selection: rank on the training split only (balanced), keep top-K.
    rank_pipe = _fit_xgb(feature_cols, weighted=True)
    top_cols = [name for name, _ in estimator_feature_importance(rank_pipe, feature_cols)[:top_k]]
    sel_pipe = _fit_xgb(top_cols, weighted=True)
    variants.append({
        "variant": f"balanced_top{top_k}_features",
        "n_features": len(top_cols), "weighted": True,
        "top_features": top_cols, **_score(sel_pipe, top_cols),
    })
    return variants


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
_REG_LOWER_BETTER = ("mae", "rmse", "mape")
_CLF_HIGHER_BETTER = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")


def compare_metrics(
    baseline: Dict[str, object], optimized: Dict[str, object], *, task: str
) -> List[dict]:
    """Per-metric baseline-vs-optimized deltas with an explicit verdict."""
    if task in CLASSIFICATION_TASKS:
        keys, higher_better = _CLF_HIGHER_BETTER, True
    else:
        keys = ("mae", "rmse", "r2", "mape")
        higher_better = None  # mixed: r2 higher, others lower

    rows = []
    for key in keys:
        b, o = baseline.get(key), optimized.get(key)
        if b is None or o is None:
            continue
        improved = (o > b) if (
            higher_better if higher_better is not None else key == "r2"
        ) else (o < b)
        rows.append({
            "metric": key,
            "baseline": float(b),
            "optimized": float(o),
            "delta": float(o) - float(b),
            "improved": bool(improved),
        })
    return rows


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_task_models(result: dict, models_dir: Path | str = OPTIMIZED_MODELS_DIR) -> Dict[str, str]:
    """Persist the selected optimized pipeline + per-family candidates."""
    task_dir = Path(models_dir) / result["task"]
    task_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    selected_path = task_dir / "optimized.joblib"
    joblib.dump(result["selected_pipeline"], selected_path, compress=3)
    written["optimized"] = str(selected_path)

    for family, entry in result["families"].items():
        path = task_dir / f"{family}.joblib"
        joblib.dump(entry["pipeline"], path, compress=3)
        written[family] = str(path)

    params_path = task_dir / "best_params.json"
    params_path.write_text(
        json.dumps(
            {
                "task": result["task"],
                "selected_family": result["selected_family"],
                "best_params": result["selected_best_params"],
                "cv_score": result["selected_cv_score"],
                "primary_metric": result["primary_metric"],
                "families": {
                    f: {"best_params": e["best_params"], "cv_score": e["cv_score"]}
                    for f, e in result["families"].items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    written["best_params"] = str(params_path)
    return written


def save_manifest(payload: dict, models_dir: Path | str = OPTIMIZED_MODELS_DIR) -> Path:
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


def _per_class_from_cm(cm: np.ndarray, names: Sequence[str]) -> List[dict]:
    """Per-class precision/recall/F1/support derived from a confusion matrix."""
    cm = np.asarray(cm, dtype=float)
    rows = []
    for i, name in enumerate(names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append({
            "class": name, "support": int(cm[i, :].sum()),
            "precision": precision, "recall": recall, "f1": f1,
        })
    return rows


def _verdict(improved: bool) -> str:
    return "improved" if improved else "degraded"


def build_report_markdown(payload: dict) -> str:
    """Compose the Phase 8 optimization report."""
    split = payload["split"]
    tasks = payload["tasks"]
    baseline = payload["baseline"]

    span = split["time_span"]
    split_rows = [
        ("Train", "70%", split["n_timestamps_by_split"]["train"], split["rows_by_split"]["train"],
         span["train"][0] if span["train"] else "n/a", span["train"][1] if span["train"] else "n/a"),
        ("Validation", "15%", split["n_timestamps_by_split"]["val"], split["rows_by_split"]["val"],
         span["val"][0] if span["val"] else "n/a", span["val"][1] if span["val"] else "n/a"),
        ("Test", "15%", split["n_timestamps_by_split"]["test"], split["rows_by_split"]["test"],
         span["test"][0] if span["test"] else "n/a", span["test"][1] if span["test"] else "n/a"),
    ]

    # --- baseline review table ---
    base_rows = []
    for task in ALL_TASKS:
        b = baseline[task]
        mv = b["val"]
        if task in CLASSIFICATION_TASKS:
            base_rows.append((task, b["model"], "f1_macro", _fmt(mv["f1_macro"]),
                              "accuracy", _fmt(mv["accuracy"])))
        else:
            base_rows.append((task, b["model"], "rmse", _fmt(mv["rmse"]),
                              "r2", _fmt(mv["r2"])))
    baseline_table = _table(
        base_rows, ["Task", "Best baseline", "Metric", "Value", "Metric", "Value"]
    )

    # --- search-space tables ---
    def _space_table(space: Dict[str, object]) -> str:
        rows = [(k.replace("model__", ""), str(v)) for k, v in space.items()]
        return _table(rows, ["Hyper-parameter", "Search distribution"])

    # --- per-task sections ---
    sections = []
    for idx, task in enumerate(ALL_TASKS, start=1):
        r = tasks[task]
        b = baseline[task]
        is_clf = task in CLASSIFICATION_TASKS

        # family comparison (validation)
        fam_rows = []
        for fam, e in r["families"].items():
            mv = e["val_metrics"]
            mark = " **(selected)**" if fam == r["selected_family"] else ""
            if is_clf:
                fam_rows.append((fam + mark, _fmt(e["cv_score"]), _fmt(mv["accuracy"]),
                                 _fmt(mv["f1_macro"]), _fmt(mv["f1_weighted"])))
            else:
                fam_rows.append((fam + mark, _fmt(e["cv_score"]), _fmt(mv["mae"]),
                                 _fmt(mv["rmse"]), _fmt(mv["r2"]), _fmt(mv["mape"])))
        fam_header = (["Family", "CV score", "Accuracy", "F1(macro)", "F1(weighted)"] if is_clf
                      else ["Family", "CV score", "MAE", "RMSE", "R2", "MAPE"])

        param_rows = [(k, _fmt(v) if isinstance(v, float) else str(v))
                      for k, v in r["selected_best_params"].items()]

        # baseline vs optimized comparison
        comp_rows = []
        for row in r["comparison"]:
            comp_rows.append((row["metric"], _fmt(row["baseline"]), _fmt(row["optimized"]),
                              _fmt(row["delta"]), _verdict(row["improved"])))

        test = r["test_eval"]["test"]
        if is_clf:
            test_rows = [("Accuracy", _fmt(test["accuracy"])),
                         ("Precision (macro)", _fmt(test["precision_macro"])),
                         ("Recall (macro)", _fmt(test["recall_macro"])),
                         ("F1 (macro)", _fmt(test["f1_macro"])),
                         ("F1 (weighted)", _fmt(test["f1_weighted"]))]
        else:
            test_rows = [("MAE", _fmt(test["mae"])), ("RMSE", _fmt(test["rmse"])),
                         ("R2", _fmt(test["r2"])), ("MAPE", _fmt(test["mape"])),
                         ("MAPE rows evaluated", f"{test['mape_n_evaluated']:,}"),
                         ("MAPE zero rows excluded", f"{test['mape_n_zero_excluded']:,}")]
        test_table = _table(test_rows, ["Metric", "Value"])

        builtin_top = _table([(n, _fmt(v)) for n, v in r["builtin_importance"][:TOP_K_FEATURES]],
                             ["Feature", "Importance (built-in)"])
        perm_top = _table([(n, _fmt(v)) for n, v in r["permutation_importance"][:10]],
                          ["Feature", "Permutation importance (validation)"])

        heading = f"### 6.{idx} {task} ({r['kind']} -> `{r['target']}`)"
        extra = ""
        if is_clf:
            cm = np.array(test["confusion_matrix"])
            extra = f"""
**Confusion matrix (rows = actual, cols = predicted)** — order {list(ml_models.CONGESTION_ORDER)}:

```
{cm}
```

**Classification report (test):**

```
{test['classification_report']}
```
"""
        sections.append(f"""{heading}

**Family comparison on validation** (selection metric: `{r['primary_metric']}`):

{_table(fam_rows, fam_header)}

**Selected family:** `{r['selected_family']}`. **Best hyper-parameters:**

{_table(param_rows, ["Hyper-parameter", "Value"])}

**Baseline vs optimized (validation):**

{_table(comp_rows, ["Metric", "Phase 7 baseline", "Phase 8 optimized", "Delta (opt - base)", "Verdict"])}

**Test-set metrics for the optimized model** (test previously held out):

{test_table}
{extra}
**Top {TOP_K_FEATURES} features (built-in importance):**

{_table([(n, _fmt(v)) for n, v in r["builtin_importance"][:TOP_K_FEATURES]], ["Feature", "Importance"])}

**Permutation importance — top 10 (validation split):**

{perm_top}
""")

    # --- congestion analysis summary ---
    cong = tasks.get("congestion")
    cong_block = ""
    if cong is not None:
        b = baseline["congestion"]
        names = list(ml_models.CONGESTION_ORDER)
        bcm = np.array(b["test"]["confusion_matrix"])
        ocm = np.array(cong["test_eval"]["test"]["confusion_matrix"])
        b_per = {row["class"]: row for row in _per_class_from_cm(bcm, names)}
        o_per = {row["class"]: row for row in _per_class_from_cm(ocm, names)}
        class_rows = [
            (
                name,
                o_per[name]["support"],
                _fmt(b_per[name]["precision"]), _fmt(o_per[name]["precision"]),
                _fmt(b_per[name]["recall"]), _fmt(o_per[name]["recall"]),
                _fmt(b_per[name]["f1"]), _fmt(o_per[name]["f1"]),
            )
            for name in names
        ]
        heavy_severe = ""
        if ocm.shape == (4, 4):
            heavy_severe = (
                f"- Actual **Heavy** predicted Severe: {int(ocm[2, 3])}; "
                f"Actual **Severe** predicted Heavy: {int(ocm[3, 2])}\n"
                f"- Actual Moderate predicted Heavy: {int(ocm[1, 2])}; "
                f"Actual Heavy predicted Moderate: {int(ocm[2, 1])}"
            )
        ablation = cong.get("ablation") or []
        ab_table = (
            _table(
                [(v["variant"], v["n_features"], _fmt(v["f1_macro"]), _fmt(v["accuracy"]))
                 for v in ablation],
                ["Variant (train-fit / val-scored)", "Features", "F1 (macro)", "Accuracy"],
            )
            if ablation else "n/a"
        )
        cong_block = f"""## 7. Congestion-class analysis

Per-class test-set precision / recall / F1 (Phase 7 baseline → Phase 8 optimized):

{_table(class_rows, ["Class", "Test support", "P (base)", "P (opt)", "R (base)", "R (opt)", "F1 (base)", "F1 (opt)"])}

The rare, adjacent severity classes are the hard cases; the off-diagonal mass is
concentrated between neighbouring levels:

{heavy_severe}

### 7.1 Imbalance & feature-selection ablation (validation split only)

Ablation isolates the effect of class weighting and feature selection. Every
variant shares the tuned XGBoost hyper-parameters, is fit on the training split
and scored on the validation split — the test split is never consulted.

{ab_table}

Imbalance is handled purely with class/sample weights applied **inside** the
estimator, so no row is duplicated and no oversampling crosses a timestamp
boundary. Unlabelled congestion rows are excluded, never imputed. Feature
selection keeps the top-{CONGESTION_ABLATION_TOP_K} features ranked on the
training split only.
"""

    # --- features used / recommended models ---
    recommended = []
    for task in ALL_TASKS:
        r = tasks[task]
        metric = r["primary_metric"]
        row = next((x for x in r["comparison"] if x["metric"] == metric), None)
        improved = bool(row and row["improved"])
        recommended.append((
            task,
            f"{r['selected_family']} (Phase 8)",
            "keep Phase 8 optimized" if improved else "keep Phase 7 baseline",
            metric,
            _fmt(baseline[task]["val"][metric]),
            _fmt(r["selected_val_metrics"][metric]),
            _fmt(row["delta"]) if row else "n/a",
        ))

    return f"""# FlowCast — Phase 8: Classical ML Model Optimization Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 8 — Classical ML Model Optimization
**Input dataset:** `data/processed/flowcast_features.csv`
**Baseline (Phase 7):** `models/classical/` + `reports/classical_ml_baseline_report.md`
**Optimization module:** `src/optimize.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset. No number is
> estimated or fabricated. Phase 7 baseline artifacts are read-only and are
> **never modified**. No deep-learning model, no dashboard, no random
> train/test splitting and no test-data tuning are used.

---

## 1. Optimization strategy

1. **Baseline review** - the best Phase 7 model per task was read from
   `models/classical/manifest.json`.
2. **Identical chronological split** - Phase 7's `src.ml_models.time_split`
   is reused verbatim (same 70/15/15 timestamp boundaries).
3. **Controlled search** - one `RandomizedSearchCV` per task/family with a
   **chronological, timestamp-grouped** expanding-window CV
   (`TimestampGroupTimeSeriesSplit`). Tuning sees only the training
   split; the model is chosen on the validation split.
4. **Feature importance** - built-in importance (XGBoost gain / Random Forest
   impurity) plus permutation importance computed **on the validation split
   only**.
5. **Comparison & selection** - baseline and optimized validation metrics are
   compared; the optimized model is kept only where it genuinely helps.
6. **Test set held out** until the final selected model is fixed.

Search budgets (deliberately modest — no exhaustive tuning): XGBoost
`n_iter={payload['search_n_iter']}`, Random Forest `n_iter={payload['rf_n_iter']}`,
`cv_splits={split['cv_splits']}`.

## 2. Chronological validation strategy

Folds are built from contiguous *timestamp* blocks. For fold *i* the training
set is every timestamp up to block *i* and the validation set is block *i+1*;
therefore `max(train timestamps) < min(validation timestamps)` in every fold and
all road segments of a timestamp stay on one side of the split.

## 3. Baseline review (Phase 7 best model per task)

{baseline_table}

## 4. Hyperparameter search spaces

**XGBoost** (regression & classification):

{_space_table(payload['spaces']['xgboost'])}

**Random Forest** (regression & classification):

{_space_table(payload['spaces']['random_forest'])}

## 5. Time split boundaries (unchanged from Phase 7)

{_table(split_rows, ["Split", "Share", "Timestamps", "Rows", "Start", "End"])}

The test split is **held out** until the optimized model per task is fixed. The
Phase 8 split is produced by the exact same function as Phase 7, so the numbers
above match `reports/classical_ml_baseline_report.md`.

## 6. Optimization results per task

{chr(10).join(sections)}

{cong_block}
## 8. Limitations & observations

1. **Diminishing returns on volume/speed.** Recent-history lags already explain
   most variance, so tuning yields modest gains; large jumps would be suspicious.
2. **Congestion is the hard task.** Rare Heavy/Severe classes and the ordinal
   adjacency of the scale keep macro-F1 well below accuracy.
3. **Controlled, not exhaustive search.** `RandomizedSearchCV` explores a small
   random subset of a bounded space; a wider search could move results slightly.
4. **No oversampling across time.** Imbalance is handled with class/sample
   weights only — no row duplication and no resampling that would cross a
   timestamp boundary.
5. **Permutation importance is sampled** from the validation split (capped rows)
   for runtime; it is used for interpretation, never for test-time selection.
6. **Seasonal coverage** remains Jan–May only.

## 9. Recommended models for Phase 9

Selection is by the primary validation metric only (`rmse`, lower is better, for
regression; `f1_macro`, higher is better, for classification). Where the
optimized model did not beat the Phase 7 baseline on that metric, the Phase 7
baseline is the recommended model.

{_table(recommended, ["Task", "Recommended model", "Keep", "Primary metric", "Baseline (val)", "Optimized (val)", "Delta"])}
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _serialisable_task(result: dict) -> dict:
    return {
        "task": result["task"],
        "kind": result["kind"],
        "target": result["target"],
        "primary_metric": result["primary_metric"],
        "partition": result["partition"],
        "selected_family": result["selected_family"],
        "selected_cv_score": result["selected_cv_score"],
        "selected_best_params": result["selected_best_params"],
        "selected_val_metrics": result["selected_val_metrics"],
        "families": {
            f: {
                "family": e["family"],
                "best_params": e["best_params"],
                "cv_score": e["cv_score"],
                "val_metrics": e["val_metrics"],
            }
            for f, e in result["families"].items()
        },
        "comparison": result["comparison"],
        "builtin_importance": result["builtin_importance"],
        "permutation_importance": result["permutation_importance"],
        "ablation": result.get("ablation"),
        "test_eval": result["test_eval"],
    }


def run(
    features_path: Path | str | None = None,
    *,
    models_dir: Path | str = OPTIMIZED_MODELS_DIR,
    report_path: Path | str | None = None,
    figures_dir: Path | str = FIGURES_DIR,
    baseline_manifest: Path | str | None = None,
    search_n_iter: int = DEFAULT_SEARCH_N_ITER,
    rf_n_iter: int = DEFAULT_RF_N_ITER,
    cv_splits: int = DEFAULT_CV_SPLITS,
    seed: int = RANDOM_SEED,
) -> dict:
    """Tune, compare, save and report optimized classical models."""
    df = load_features(features_path)
    feature_cols = get_feature_columns(df)

    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")

    split = ml_models.time_split(df)
    baseline = review_baseline(baseline_manifest)

    figures_dir = Path(figures_dir)
    results: Dict[str, dict] = {}
    artifacts: Dict[str, Dict[str, str]] = {}

    for task in ALL_TASKS:
        result = optimize_task(
            df, split, task,
            feature_cols=feature_cols,
            search_n_iter=search_n_iter, rf_n_iter=rf_n_iter, cv_splits=cv_splits,
            baseline=baseline.get(task),
        )
        result["test_eval"] = evaluate_selected_on_test(result)
        result["comparison"] = compare_metrics(
            baseline[task]["val"], result["selected_val_metrics"], task=task
        )
        if task in CLASSIFICATION_TASKS:
            result["ablation"] = congestion_ablation(
                df, split, feature_cols=feature_cols,
                base_params=result["families"]["xgboost"]["best_params"], seed=seed,
            )

        plot_top_features(
            result["builtin_importance"],
            title=f"{task}: top {TOP_K_FEATURES} features (built-in importance)",
            path=figures_dir / f"{task}_builtin_importance.png",
        )
        plot_top_features(
            result["permutation_importance"],
            title=f"{task}: top {TOP_K_FEATURES} permutation importance (validation)",
            path=figures_dir / f"{task}_permutation_importance.png",
        )

        artifacts[task] = save_task_models(result, models_dir=models_dir)
        results[task] = result

    payload = {
        "phase": 8,
        "n_records": int(len(df)),
        "n_features": len(feature_cols),
        "search_n_iter": int(search_n_iter),
        "rf_n_iter": int(rf_n_iter),
        "seed": seed,
        "spaces": {
            "xgboost": {k.replace("model__", ""): _dist_repr(v) for k, v in xgboost_space().items()},
            "random_forest": {k.replace("model__", ""): _dist_repr(v) for k, v in random_forest_space().items()},
        },
        "split": {
            "fractions": split["fractions"],
            "cv_splits": int(cv_splits),
            "n_timestamps": split["n_timestamps"],
            "n_timestamps_by_split": split["n_timestamps_by_split"],
            "time_span": split["time_span"],
            "rows_by_split": split["rows_by_split"],
        },
        "baseline": {
            task: {"model": b["model"], "primary_metric": b["primary_metric"],
                   "val": b["val"], "test": b["test"], "test_n": b["test_n"]}
            for task, b in baseline.items() if task in ALL_TASKS
        },
        "tasks": {t: _serialisable_task(r) for t, r in results.items()},
        "artifacts": artifacts,
        "congestion_labels": list(ml_models.CONGESTION_ORDER),
    }

    manifest_path = save_manifest(evaluate.round_floats(payload), models_dir=models_dir)
    payload["manifest"] = str(manifest_path)

    resolved_report = Path(report_path) if report_path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(build_report_markdown(payload), encoding="utf-8")
    payload["report"] = str(resolved_report)

    payload["fitted_results"] = results
    return payload


def _dist_repr(dist) -> str:
    """Human-readable one-line summary of a scipy distribution."""
    base = getattr(dist, "dist", None)
    name = getattr(base, "name", type(dist).__name__)
    args = getattr(dist, "args", ())
    if name == "randint" and len(args) >= 2:
        return f"randint[{args[0]}, {args[1]})"
    if name == "loguniform" and len(args) >= 2:
        return f"loguniform[{args[0]:g}, {args[1]:g}]"
    if name == "uniform" and len(args) >= 2:
        return f"uniform[{args[0]:g}, {args[0] + args[1]:g}]"
    return str(dist)


def main() -> None:
    """Run the full Phase 8 pipeline and print a concise summary."""
    payload = run()
    print(f"records={payload['n_records']:,}  features={payload['n_features']}")
    for task, r in payload["tasks"].items():
        metric = r["primary_metric"]
        base = r["selected_val_metrics"][metric]
        b = payload["baseline"][task]["val"][metric]
        print(f"[{task}] selected={r['selected_family']}  "
              f"val_{metric}: base={b:.4f} -> opt={base:.4f}  "
              f"test_n={r['test_eval']['n_test']:,}")
    print(f"report -> {payload['report']}")
    print(f"manifest -> {payload['manifest']}")


if __name__ == "__main__":
    main()
