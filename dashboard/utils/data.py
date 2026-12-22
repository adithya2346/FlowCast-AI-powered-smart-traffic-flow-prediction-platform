"""FlowCast dashboard - cached, read-only data and model access (Phase 13).

This module is the single place where the dashboard touches the filesystem. It
exposes:

* :func:`features` - the Phase 5 engineered dataset (read-only, memoised).
* :func:`service` - the Phase 12 :class:`src.prediction_service.PredictionService`.
* :func:`prediction_manifest`, :func:`benchmark_manifest`,
  :func:`optimized_manifest`, :func:`classical_manifest` - the JSON manifests
  produced by earlier phases (model metrics, feature importance, split info).
* small aggregation helpers (:func:`dataset_status`, :func:`road_summary`,
  :func:`hourly_profile`, :func:`dow_profile`, :func:`congestion_share`) used by
  the historical / heatmap / comparison views.

Design notes
------------
* Everything here is **read-only**. No view retrains a model or mutates a
  dataset; the dashboard only *displays* persisted Phase 5-12 artefacts.
* Caching uses :func:`functools.lru_cache` rather than ``st.cache_*`` so the
  helpers behave identically inside a running Streamlit app and inside the
  headless unit tests (no Streamlit runtime required).
* No fabricated values: every number returned is read from a real artefact.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Allow ``import dashboard.utils.data`` regardless of the working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ml_models  # noqa: E402
from src.prediction_service import PredictionService  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_CSV: Path = PROCESSED_DIR / "flowcast_features.csv"

MODELS_FINAL: Path = PROJECT_ROOT / "models" / "final"
MODELS_OPTIMIZED: Path = PROJECT_ROOT / "models" / "optimized"

PREDICTION_MANIFEST: Path = MODELS_FINAL / "prediction" / "manifest.json"
BENCHMARK_MANIFEST: Path = MODELS_FINAL / "benchmark_manifest.json"
CLASSICAL_MANIFEST: Path = MODELS_FINAL / "classical" / "manifest.json"
OPTIMIZED_MANIFEST: Path = MODELS_OPTIMIZED / "manifest.json"
DEEP_LEARNING_MANIFEST: Path = MODELS_FINAL / "deep_learning" / "manifest.json"

CONGESTION_ORDER: tuple = ml_models.CONGESTION_ORDER
CONGESTION_LABEL_MAP: Dict[str, int] = ml_models.CONGESTION_LABEL_MAP

# Observed (non-predicted) columns used by the historical and weather views.
OBSERVED_COLUMNS: tuple = (
    "road_id", "road_name", "timestamp", "traffic_volume", "avg_speed",
    "occupancy", "congestion_level", "travel_time", "accident_count",
    "weather_condition", "temperature", "rainfall", "visibility",
)


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    """Read a JSON manifest. Returns ``{}`` when the file does not exist."""
    if not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def features() -> pd.DataFrame:
    """Load and memoise the engineered feature dataset (read-only).

    Raises :class:`FileNotFoundError` if the Phase 5 dataset is absent so the
    dashboard can show an actionable message instead of an empty page.
    """
    if not FEATURES_CSV.is_file():
        raise FileNotFoundError(
            f"Engineered dataset not found: {FEATURES_CSV}. "
            "Run the Phase 5 pipeline (python -m src.features)."
        )
    return pd.read_csv(FEATURES_CSV, low_memory=False)


@lru_cache(maxsize=1)
def service() -> PredictionService:
    """Memoised Phase 12 prediction service (loads the trained models once)."""
    return PredictionService()


@lru_cache(maxsize=1)
def prediction_manifest() -> dict:
    """Phase 12 prediction-engine manifest (model metrics, confidence metadata)."""
    return _read_json(PREDICTION_MANIFEST)


@lru_cache(maxsize=1)
def benchmark_manifest() -> dict:
    """Phase 11 classical-vs-deep-learning benchmark manifest."""
    return _read_json(BENCHMARK_MANIFEST)


@lru_cache(maxsize=1)
def classical_manifest() -> dict:
    """Phase 9 selected-current-model manifest."""
    return _read_json(CLASSICAL_MANIFEST)


@lru_cache(maxsize=1)
def optimized_manifest() -> dict:
    """Phase 8 optimisation manifest (feature importance, tuning, comparison)."""
    return _read_json(OPTIMIZED_MANIFEST)


@lru_cache(maxsize=1)
def deep_learning_manifest() -> dict:
    """Phase 10 deep-learning manifest (training histories, configs)."""
    return _read_json(DEEP_LEARNING_MANIFEST)


@lru_cache(maxsize=1)
def forecast_all() -> Dict[str, dict]:
    """Latest-state prediction for every road across all horizons (memoised).

    Used by the congestion-heatmap and road-comparison views; computing all 25
    segments once and caching avoids repeating the work on every widget change.
    """
    return service().predict_all()


@lru_cache(maxsize=4)
def test_predictions(task: str) -> tuple:
    """Actual vs predicted values for a selected model on the untouched test split.

    ``task`` is one of ``traffic_volume``, ``avg_speed`` (regression) or
    ``congestion`` (classification). Returns ``(y_true, y_pred)`` as lists,
    recomputed with the very model the engine uses - no stored values are faked.
    """
    import joblib

    df = features()
    manifest = prediction_manifest()
    entry = (manifest.get("current_models") or {}).get(task)
    if not entry:
        raise KeyError(f"no current model recorded for task {task!r}")
    model = joblib.load(MODELS_FINAL / entry["file"])
    split = ml_models.time_split(df)
    X = df[manifest["feature_columns"]]
    mask = split["masks"]["test"]

    if task == "congestion":
        y = df["target_congestion_level"].map(CONGESTION_LABEL_MAP)
        present = y.notna().to_numpy()
        m = mask & present
        pred = model.predict(X[m])
        return y[m].astype(int).to_numpy().tolist(), [int(p) for p in pred]

    y = pd.to_numeric(df[entry["target"]], errors="coerce")
    present = y.notna().to_numpy()
    m = mask & present
    pred = model.predict(X[m])
    return y[m].to_numpy().tolist(), [float(p) for p in pred]


def clear_caches() -> None:
    """Clear every memoised loader (used by the data-refresh module)."""
    for fn in (
        features, service, forecast_all, test_predictions, prediction_manifest,
        benchmark_manifest, classical_manifest, optimized_manifest, deep_learning_manifest,
    ):
        fn.cache_clear()


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------
def road_options(df: Optional[pd.DataFrame] = None) -> List[str]:
    """Sorted road-segment ids available in the dataset."""
    df = features() if df is None else df
    return sorted(str(r) for r in df["road_id"].dropna().unique())


def road_names(df: Optional[pd.DataFrame] = None) -> Dict[str, str]:
    """Mapping ``road_id -> road_name`` (``road_id`` when no name is present)."""
    df = features() if df is None else df
    if "road_name" not in df.columns:
        return {r: r for r in road_options(df)}
    pairs = df[["road_id", "road_name"]].dropna().drop_duplicates("road_id")
    return {str(r): str(n) for r, n in zip(pairs["road_id"], pairs["road_name"])}


def latest_timestamp(df: Optional[pd.DataFrame] = None) -> Optional[str]:
    """ISO timestamp of the most recent observed record (or ``None``)."""
    df = features() if df is None else df
    if "timestamp" not in df.columns or df.empty:
        return None
    ts = pd.to_datetime(df["timestamp"], errors="coerce").max()
    return None if pd.isna(ts) else ts.isoformat()


def dataset_status(df: Optional[pd.DataFrame] = None) -> dict:
    """Compact description of the dataset for the sidebar / status strip."""
    df = features() if df is None else df
    ts = pd.to_datetime(df["timestamp"], errors="coerce") if "timestamp" in df.columns else None
    manifest = prediction_manifest()
    return {
        "path": str(FEATURES_CSV),
        "n_records": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_segments": int(df["road_id"].nunique()) if "road_id" in df.columns else 0,
        "n_features": len(manifest.get("feature_columns", [])),
        "start": None if ts is None else ts.min().isoformat(),
        "end": None if ts is None else ts.max().isoformat(),
        "missing_pct": round(float(df.isna().mean().mean()) * 100.0, 2),
    }


def model_status() -> dict:
    """Summary of the loaded models for the sidebar / status strip."""
    info = service().status()
    manifest = prediction_manifest()
    info["generated_at"] = manifest.get("generated_at")
    info["accident_roc_auc"] = (manifest.get("accident_risk") or {}).get("roc_auc_test")
    return info


def confidence_method() -> dict:
    """Documented confidence method from the manifest (may be empty)."""
    return dict(prediction_manifest().get("confidence", {}))


def engine_limitations() -> List[str]:
    """Documented limitations of the prediction engine."""
    return list(prediction_manifest().get("limitations", []))


def feature_importance(task: str, kind: str = "permutation", top: Optional[int] = None):
    """Ranked feature importance for a task from the Phase 8 optimisation run.

    ``kind`` is ``"permutation"`` or ``"builtin"``. Returns a list of
    ``(feature, value)`` tuples, most important first. Values are read from the
    real optimisation manifest - nothing is fabricated.
    """
    key = {
        "permutation": "permutation_importance",
        "builtin": "builtin_importance",
    }.get(kind)
    if key is None:
        raise ValueError(f"unknown importance kind: {kind!r}")
    entry = (optimized_manifest().get("tasks") or {}).get(task, {})
    values = entry.get(key) or []
    ranked = sorted(values, key=lambda kv: abs(float(kv[1])), reverse=True)
    return ranked[:top] if top else ranked


# ---------------------------------------------------------------------------
# Aggregation helpers (read-only transforms used by the views)
# ---------------------------------------------------------------------------
def _observed(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a current-window traffic observation."""
    if "traffic_volume" not in df.columns:
        return df.iloc[0:0]
    return df[df["traffic_volume"].notna()]


def road_summary(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-road observed summary: mean volume, mean speed, congestion share."""
    df = features() if df is None else df
    obs = _observed(df)
    if obs.empty:
        return pd.DataFrame(columns=["road_id", "traffic_volume", "avg_speed", "congestion_level"])
    grouped = obs.groupby("road_id", sort=True)
    out = pd.DataFrame({
        "road_id": grouped.size().index,
        "n_obs": grouped.size().to_numpy(),
        "traffic_volume": grouped["traffic_volume"].mean().to_numpy(),
        "avg_speed": grouped["avg_speed"].mean().to_numpy(),
        "occupancy": grouped["occupancy"].mean().to_numpy(),
        "travel_time": grouped["travel_time"].mean().to_numpy(),
        "accident_rate": grouped["accident_count"].apply(
            lambda s: float((pd.to_numeric(s, errors="coerce") > 0).mean())
        ).to_numpy(),
    })
    share = congestion_share(obs, by="road_id")
    if not share.empty:
        wide = share.pivot(index="road_id", columns="congestion_level",
                           values="share").reset_index()
        wide.columns = ["road_id"] + [f"share_{c}" for c in wide.columns[1:]]
        out = out.merge(wide, on="road_id", how="left")
    if "road_name" in obs.columns:
        names = road_names(obs)
        out.insert(1, "road_name", out["road_id"].map(names))
    return out


def congestion_share(df: Optional[pd.DataFrame] = None, by: Optional[str] = None) -> pd.DataFrame:
    """Share of observed windows per congestion level, optionally grouped ``by``."""
    df = features() if df is None else df
    obs = df[df["congestion_level"].notna()] if "congestion_level" in df.columns else df.iloc[0:0]
    if obs.empty:
        cols = ["road_id", "congestion_level", "count", "share"] if by else [
            "congestion_level", "count", "share"
        ]
        return pd.DataFrame(columns=cols)
    if by:
        counts = obs.groupby([by, "congestion_level"]).size().rename("count").reset_index()
        totals = counts.groupby(by)["count"].transform("sum")
        counts["share"] = counts["count"] / totals
        return counts
    counts = obs["congestion_level"].value_counts().rename_axis("congestion_level").reset_index(name="count")
    counts["share"] = counts["count"] / int(counts["count"].sum())
    return counts


def hourly_profile(df: Optional[pd.DataFrame] = None, metric: str = "traffic_volume",
                   road_id: Optional[str] = None) -> pd.DataFrame:
    """Mean ``metric`` by hour-of-day (optionally for a single road)."""
    df = features() if df is None else df
    if road_id is not None:
        df = df[df["road_id"].astype(str) == str(road_id)]
    if "hour" not in df.columns and "timestamp" in df.columns:
        df = df.assign(hour=pd.to_datetime(df["timestamp"], errors="coerce").dt.hour)
    if "hour" not in df.columns or metric not in df.columns:
        return pd.DataFrame(columns=["hour", metric])
    out = (df[["hour", metric]].dropna().groupby("hour")[metric].mean()
           .reindex(range(24)).rename("value").reset_index())
    return out


def dow_profile(df: Optional[pd.DataFrame] = None, metric: str = "traffic_volume",
                road_id: Optional[str] = None) -> pd.DataFrame:
    """Mean ``metric`` by day-of-week (0 = Monday)."""
    df = features() if df is None else df
    if road_id is not None:
        df = df[df["road_id"].astype(str) == str(road_id)]
    if "day_of_week" not in df.columns or metric not in df.columns:
        return pd.DataFrame(columns=["day_of_week", metric])
    out = (df[["day_of_week", metric]].dropna().groupby("day_of_week")[metric].mean()
           .reindex(range(7)).rename("value").reset_index())
    return out


def heatmap_matrix(df: Optional[pd.DataFrame] = None, *, by: str = "hour",
                   roads: Optional[List[str]] = None) -> pd.DataFrame:
    """Road x time-bucket matrix of *numeric* congestion severity (0-3).

    The matrix is built from observed congestion labels mapped to their ordinal
    level; empty cells stay ``NaN`` so the heatmap shows real gaps.
    """
    df = features() if df is None else df
    obs = df[df["congestion_level"].notna()].copy()
    if roads is not None:
        obs = obs[obs["road_id"].astype(str).isin([str(r) for r in roads])]
    if obs.empty:
        return pd.DataFrame()
    obs["_severity"] = obs["congestion_level"].map(CONGESTION_LABEL_MAP)
    if by == "hour" and "hour" not in obs.columns:
        obs["hour"] = pd.to_datetime(obs["timestamp"], errors="coerce").dt.hour
    if by not in obs.columns:
        raise KeyError(f"cannot bucket congestion by {by!r}")
    pivot = obs.pivot_table(index="road_id", columns=by, values="_severity", aggfunc="mean")
    return pivot.sort_index()


def timeline(df: Optional[pd.DataFrame] = None, *, road_id: str,
             columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Chronological observed timeline for one road (for the trend views)."""
    df = features() if df is None else df
    cols = columns or ["timestamp", "traffic_volume", "avg_speed", "occupancy",
                       "congestion_level", "travel_time"]
    cols = [c for c in cols if c in df.columns]
    sub = df[df["road_id"].astype(str) == str(road_id)][cols].copy()
    if "timestamp" in sub.columns:
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], errors="coerce")
        sub = sub.sort_values("timestamp")
    return sub.reset_index(drop=True)
