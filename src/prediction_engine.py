"""FlowCast - Phase 12: multi-horizon prediction engine.

Connects the trained FlowCast models to a reusable prediction engine that
produces, for any road segment, the current-window traffic state and the
30/60/90/120-minute forecasts.

What the engine predicts
------------------------
* **Traffic volume** - current window (the Phase 9 selected model) and
  *horizon-specific* 30/60/90/120-minute forecasts.
* **Average speed** - current window and horizon-specific forecasts (km/h).
* **Congestion level** - current window from the selected classifier; future
  horizons are derived from the *predicted future speed* using class speed
  centres learned from the training split (no future congestion labels exist
  in the dataset - this limitation is documented below).
* **Estimated travel time** - from a validated, data-derived per-road segment
  length and the predicted speed.
* **Accident-risk probability** - a dedicated binary classifier trained on
  ``target_accident_risk`` and evaluated with ROC-AUC.
* **Prediction confidence** - an empirical, residual-based score with an
  explicit calibration check (see *Confidence method*).

Horizon-specific models (no shortcut)
-------------------------------------
The 30/60/90/120-minute forecasts come from models trained **directly on the
future target columns** (``target_traffic_volume_{h}min`` /
``target_avg_speed_{h}min``). The current-window models are never relabelled as
future predictions.

Travel-time derivation
----------------------
The dataset has no explicit road-length column, but ``travel_time`` (minutes)
and ``avg_speed`` (km/h) are related by ``travel_time = length_km / speed * 60``.
The implied length is effectively constant per road (per-road standard
deviation < 0.01 km on the full dataset), so each road's segment length is taken
as the median implied length. Estimated travel time is then
``length_km / predicted_speed * 60``.

Confidence method
-----------------
Regression confidence uses the **validation residual standard deviation**
``sigma`` for that task/horizon (models are fitted on the *training* split,
``sigma`` is measured on the *validation* split)::

    half_width  = Z90 * sigma                 # Z90 = 1.645 (90% interval)
    confidence  = 1 - half_width / (|pred| + half_width)

so a small residual spread relative to the prediction yields a confidence near
1. This is a *heuristic*; its validity is checked by measuring the empirical
coverage of the ``+/- Z90*sigma`` interval on the untouched **test** split and
storing ``coverage_90`` in the manifest. If coverage is far from 90% the
residuals are not Gaussian and the score should be read as a relative signal,
not a calibrated probability. Classification confidence is the model's own
predicted class probability.

Typical use::

    from src.prediction_engine import PredictionEngine, build_engine_assets
    import pandas as pd

    build_engine_assets()                       # train + persist horizon models
    engine = PredictionEngine()
    result = engine.predict(feature_row, road_id="NL-007")

Run ``python -m src.prediction_engine`` to (re)build the horizon/accident models
and the engine manifest.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

# Allow ``python src/prediction_engine.py`` as well as ``python -m src.prediction_engine``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate  # noqa: E402
from src import features as feature_contract  # noqa: E402
from src import ml_models  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_ROOT: Path = PROJECT_ROOT / "models" / "final"
CLASSICAL_DIR: Path = MODELS_ROOT / "classical"
HORIZON_DIR: Path = MODELS_ROOT / "horizon"
ACCIDENT_DIR: Path = MODELS_ROOT / "accident_risk"
PREDICTION_DIR: Path = MODELS_ROOT / "prediction"
MANIFEST_FILENAME: str = "manifest.json"

# Forecast horizons (minutes ahead) shared with the future-target columns.
HORIZONS: Tuple[int, ...] = (30, 60, 90, 120)

# Quantities predicted at every horizon.
REGRESSION_METRICS: Tuple[str, ...] = ("traffic_volume", "avg_speed")

# Current-window ("now") targets used by the selected classical models.
CURRENT_TARGETS: Dict[str, str] = {
    "traffic_volume": "target_traffic_volume",
    "avg_speed": "target_avg_speed",
    "congestion": "target_congestion_level",
}
ACCIDENT_TARGET: str = "target_accident_risk"

# 90% two-sided normal quantile used for the residual-based interval.
Z90: float = 1.6448536269514722
# Accident risk is turned into a flag at this probability.
ACCIDENT_RISK_THRESHOLD: float = 0.5

# Observed columns surfaced by the service for "current available traffic".
OBSERVED_COLUMNS: Tuple[str, ...] = (
    "road_id", "road_name", "timestamp", "traffic_volume", "avg_speed",
    "occupancy", "congestion_level", "travel_time", "accident_count",
    "weather_condition", "temperature", "rainfall", "visibility",
)

RANDOM_SEED: int = 42


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class PredictionError(Exception):
    """Base class for every prediction-engine failure."""


class ModelLoadError(PredictionError):
    """A required model file is missing or could not be deserialised."""


class MissingFeatureError(PredictionError):
    """The input row is missing one or more required feature columns."""


class MissingInputError(PredictionError):
    """The input row is unusable (wrong type, empty selection, ...)."""


class UnknownSegmentError(PredictionError):
    """A road segment id was requested that is not in the dataset."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def horizon_target(metric: str, horizon: int) -> str:
    """Return the future-target column, e.g. ``target_traffic_volume_30min``."""
    return f"target_{metric}_{int(horizon)}min"


def horizon_key(metric: str, horizon: int) -> str:
    """Return the manifest/joblib key, e.g. ``traffic_volume_30min``."""
    return f"{metric}_{int(horizon)}min"


def _load_joblib(path: Path | str):
    """Load a joblib artifact, raising :class:`ModelLoadError` on any problem."""
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(f"required model file is missing: {path}")
    try:
        return joblib.load(path)
    except PredictionError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise ModelLoadError(f"failed to load model '{path}': {exc}") from exc


def _xgb_regressor():
    """A fixed, documented XGBoost regressor (same family as the Phase 7 model)."""
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9,
        colsample_bytree=0.9, tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
    )


def _xgb_classifier(scale_pos_weight: float):
    """A fixed XGBoost classifier with a positive-class re-weighting."""
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9,
        colsample_bytree=0.9, tree_method="hist", random_state=RANDOM_SEED,
        n_jobs=-1, eval_metric="logloss", scale_pos_weight=float(scale_pos_weight),
    )


def _regression_spec() -> "ml_models.ModelSpec":
    return ml_models.ModelSpec("xgboost", _xgb_regressor)


def _classifier_spec(scale_pos_weight: float) -> "ml_models.ModelSpec":
    return ml_models.ModelSpec("xgboost", lambda: _xgb_classifier(scale_pos_weight))


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------
def derive_segment_lengths(df: pd.DataFrame) -> Dict[str, float]:
    """Per-road segment length (km) derived from observed speed and travel time.

    ``travel_time = length_km / speed * 60`` implies ``length_km =
    speed * travel_time / 60``; the implied length is effectively constant per
    road, so the median over all rows is used. Read-only on ``df``.
    """
    for col in ("road_id", "avg_speed", "travel_time"):
        if col not in df.columns:
            raise MissingInputError(f"dataset is missing '{col}' needed for segment lengths")

    d = pd.DataFrame({
        "road_id": df["road_id"],
        "avg_speed": pd.to_numeric(df["avg_speed"], errors="coerce"),
        "travel_time": pd.to_numeric(df["travel_time"], errors="coerce"),
    }).dropna()
    d = d[(d["avg_speed"] > 0) & (d["travel_time"] > 0)]
    if d.empty:
        return {}
    implied = d["avg_speed"] * d["travel_time"] / 60.0
    medians = implied.groupby(d["road_id"]).median()
    return {str(k): float(v) for k, v in medians.items()}


def derive_congestion_speed_centres(df: pd.DataFrame, split: dict) -> Dict[str, float]:
    """Median observed speed per congestion class, computed on the *training* split.

    Future congestion labels do not exist in the dataset, so future congestion is
    derived from the predicted future speed by nearest class centre. The centres
    use only training rows to avoid leaking validation/test information.
    """
    mask = split["masks"]["train"]
    speeds = pd.to_numeric(df.loc[mask, "avg_speed"], errors="coerce")
    labels = df.loc[mask, "congestion_level"]
    centres: Dict[str, float] = {}
    for name in ml_models.CONGESTION_ORDER:
        values = speeds[labels == name].dropna()
        if len(values):
            centres[name] = float(values.median())
    return centres


def congestion_from_speed(speed: float, centres: Mapping[str, float]) -> Tuple[str, int]:
    """Map a speed (km/h) to the nearest congestion class centre."""
    if not centres:
        raise MissingInputError("no congestion speed centres available")
    speed = float(speed)
    if not np.isfinite(speed):
        raise MissingInputError("speed must be finite to derive congestion")
    name = min(centres, key=lambda c: abs(speed - float(centres[c])))
    return name, int(ml_models.CONGESTION_LABEL_MAP[name])


def _derived_congestion_accuracy(
    df: pd.DataFrame, mask: np.ndarray, centres: Mapping[str, float]
) -> Optional[float]:
    """Accuracy of the speed->congestion rule against observed labels (reporting only)."""
    if not centres:
        return None
    sub = df.loc[mask]
    speed = pd.to_numeric(sub["avg_speed"], errors="coerce")
    label = sub["congestion_level"]
    keep = speed.notna() & label.notna()
    speed, label = speed[keep].to_numpy(), label[keep].to_numpy()
    if speed.size == 0:
        return None
    preds = np.array([congestion_from_speed(s, centres)[0] for s in speed])
    return float(np.mean(preds == label))


# ---------------------------------------------------------------------------
# Training (horizon-specific models + accident-risk classifier)
# ---------------------------------------------------------------------------
def _present(df: pd.DataFrame, target: str) -> np.ndarray:
    return pd.to_numeric(df[target], errors="coerce").notna().to_numpy()


def train_horizon_models(
    df: pd.DataFrame,
    split: dict,
    feature_cols: Sequence[str],
    *,
    models_dir: Path | str = HORIZON_DIR,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Train one XGBoost regressor per (quantity, horizon) future target.

    Each model is fitted on the training split only and scored on the validation
    split (used for the confidence ``sigma``) and the test split (reference).
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    X = df[list(feature_cols)]
    results: Dict[str, dict] = {}

    for metric in REGRESSION_METRICS:
        for horizon in HORIZONS:
            target = horizon_target(metric, horizon)
            if target not in df.columns:
                raise KeyError(f"future target column not found: {target}")

            y = pd.to_numeric(df[target], errors="coerce")
            present = y.notna().to_numpy()
            m_tr = split["masks"]["train"] & present
            m_va = split["masks"]["val"] & present
            m_te = split["masks"]["test"] & present

            pipeline = ml_models.build_pipeline(_regression_spec())
            pipeline.fit(X[m_tr], y[m_tr].to_numpy())

            y_va = y[m_va].to_numpy()
            y_te = y[m_te].to_numpy()
            val_pred = pipeline.predict(X[m_va])
            test_pred = pipeline.predict(X[m_te])

            val_metrics = evaluate.regression_metrics(y_va, val_pred)
            test_metrics = evaluate.regression_metrics(y_te, test_pred)
            sigma = float(np.std(y_va - val_pred, ddof=1)) if y_va.size > 1 else 0.0
            coverage = (
                float(np.mean(np.abs(y_te - test_pred) <= Z90 * sigma))
                if sigma > 0 and y_te.size else None
            )

            key = horizon_key(metric, horizon)
            joblib.dump(pipeline, models_dir / f"{key}.joblib", compress=3)
            results[key] = {
                "metric": metric,
                "horizon_minutes": int(horizon),
                "target": target,
                "file": f"horizon/{key}.joblib",
                "sigma": sigma,
                "coverage_90": coverage,
                "n_train": int(m_tr.sum()),
                "n_val": int(m_va.sum()),
                "n_test": int(m_te.sum()),
                "val": val_metrics,
                "test": test_metrics,
            }
            if verbose:
                print(f"  [horizon] {key:>22} val_rmse={val_metrics['rmse']:.4f} "
                      f"test_rmse={test_metrics['rmse']:.4f} "
                      f"sigma={sigma:.4f} cov90={coverage if coverage is None else round(coverage, 3)}")
    return results


def train_accident_model(
    df: pd.DataFrame,
    split: dict,
    feature_cols: Sequence[str],
    *,
    models_dir: Path | str = ACCIDENT_DIR,
    verbose: bool = True,
) -> dict:
    """Train and evaluate a binary accident-risk classifier on ``target_accident_risk``.

    The target is highly imbalanced, so the classifier uses a
    ``scale_pos_weight = negatives / positives`` re-weighting. Performance is
    reported with ROC-AUC and average precision (PR-AUC).
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if ACCIDENT_TARGET not in df.columns:
        raise KeyError(f"accident target column not found: {ACCIDENT_TARGET}")

    y = pd.to_numeric(df[ACCIDENT_TARGET], errors="coerce").fillna(0).astype(int)
    present = df[ACCIDENT_TARGET].notna().to_numpy()
    X = df[list(feature_cols)]

    m_tr = split["masks"]["train"] & present
    m_va = split["masks"]["val"] & present
    m_te = split["masks"]["test"] & present

    y_tr = y[m_tr].to_numpy()
    positives = int(y_tr.sum())
    negatives = int(y_tr.size - positives)
    scale_pos_weight = float(negatives / positives) if positives > 0 else 1.0

    pipeline = ml_models.build_pipeline(_classifier_spec(scale_pos_weight))
    pipeline.fit(X[m_tr], y_tr)

    y_va, y_te = y[m_va].to_numpy(), y[m_te].to_numpy()
    val_prob = pipeline.predict_proba(X[m_va])[:, 1]
    test_prob = pipeline.predict_proba(X[m_te])[:, 1]

    def _auc(y_true: np.ndarray, prob: np.ndarray) -> Optional[float]:
        if y_true.size and 0 < int(y_true.sum()) < y_true.size:
            return float(roc_auc_score(y_true, prob))
        return None

    def _ap(y_true: np.ndarray, prob: np.ndarray) -> Optional[float]:
        if y_true.size and int(y_true.sum()) > 0:
            return float(average_precision_score(y_true, prob))
        return None

    result = {
        "target": ACCIDENT_TARGET,
        "file": "accident_risk/selected.joblib",
        "positive_rate_train": float(positives / max(y_tr.size, 1)),
        "scale_pos_weight": scale_pos_weight,
        "threshold": ACCIDENT_RISK_THRESHOLD,
        "n_train": int(m_tr.sum()),
        "n_val": int(m_va.sum()),
        "n_test": int(m_te.sum()),
        "roc_auc_val": _auc(y_va, val_prob),
        "roc_auc_test": _auc(y_te, test_prob),
        "average_precision_val": _ap(y_va, val_prob),
        "average_precision_test": _ap(y_te, test_prob),
    }
    joblib.dump(pipeline, models_dir / "selected.joblib", compress=3)
    if verbose:
        print(f"  [accident] roc_auc val={result['roc_auc_val']} test={result['roc_auc_test']} "
              f"pr_auc test={result['average_precision_test']}")
    return result


# ---------------------------------------------------------------------------
# Manifest / asset builder
# ---------------------------------------------------------------------------
def _current_model_entry(
    df: pd.DataFrame, split: dict, X: pd.DataFrame, task: str, pipeline, rel_path: str
) -> dict:
    """Validate a selected current-window model and collect confidence metadata."""
    target = CURRENT_TARGETS[task]
    entry: dict = {"file": rel_path, "target": target}

    if task == "congestion":
        y = df[target].map(ml_models.CONGESTION_LABEL_MAP)
        present = y.notna().to_numpy()
        m_va = split["masks"]["val"] & present
        pred = pipeline.predict(X[m_va])
        entry["val"] = evaluate.classification_metrics(
            y[m_va].astype(int).to_numpy(), pred,
            labels=ml_models.CONGESTION_LABELS, target_names=ml_models.CONGESTION_ORDER,
        )
        return entry

    y = pd.to_numeric(df[target], errors="coerce")
    present = y.notna().to_numpy()
    m_va = split["masks"]["val"] & present
    m_te = split["masks"]["test"] & present
    y_va, y_te = y[m_va].to_numpy(), y[m_te].to_numpy()
    val_pred = pipeline.predict(X[m_va])
    test_pred = pipeline.predict(X[m_te])
    sigma = float(np.std(y_va - val_pred, ddof=1)) if y_va.size > 1 else 0.0
    entry["sigma"] = sigma
    entry["coverage_90"] = (
        float(np.mean(np.abs(y_te - test_pred) <= Z90 * sigma))
        if sigma > 0 and y_te.size else None
    )
    entry["val"] = evaluate.regression_metrics(y_va, val_pred)
    return entry


def build_engine_assets(
    df: Optional[pd.DataFrame] = None,
    *,
    models_root: Path | str = MODELS_ROOT,
    features_path: Path | str | None = None,
    verbose: bool = True,
) -> dict:
    """Train the horizon-specific and accident models and write the engine manifest.

    The current-window models are the models already selected in
    ``models/final/classical/<task>/selected.joblib`` (Phase 9); they are loaded
    read-only and never retrained here. Only the horizon-specific regressors and
    the accident-risk classifier are newly trained.
    """
    t_start = time.time()
    df = df if df is not None else ml_models.load_features(features_path)
    feature_cols = ml_models.get_feature_columns(df)
    if not feature_cols:
        raise MissingInputError("no feature columns found in the dataset")

    overlap = set(feature_cols) & set(feature_contract.TARGET_COLUMNS)
    if overlap:
        raise AssertionError(f"target leakage: features overlap targets: {sorted(overlap)}")

    split = ml_models.time_split(df)
    models_root = Path(models_root)
    X = df[feature_cols]

    # --- selected current-window models (read-only) -------------------------
    current_models: Dict[str, dict] = {}
    for task in CURRENT_TARGETS:
        rel = f"classical/{task}/selected.joblib"
        path = models_root / rel
        pipeline = _load_joblib(path)
        current_models[task] = _current_model_entry(df, split, X, task, pipeline, rel)
        if verbose:
            print(f"  [current] {task} loaded from {path.name}")

    # --- horizon-specific models (newly trained) ----------------------------
    if verbose:
        print("training horizon-specific models ...")
    horizon_models = train_horizon_models(
        df, split, feature_cols, models_dir=models_root / "horizon", verbose=verbose
    )

    # --- accident-risk classifier (newly trained) ---------------------------
    if verbose:
        print("training accident-risk classifier ...")
    accident = train_accident_model(
        df, split, feature_cols, models_dir=models_root / "accident_risk", verbose=verbose
    )

    # --- derived quantities -------------------------------------------------
    segment_lengths = derive_segment_lengths(df)
    speed_centres = derive_congestion_speed_centres(df, split)
    derived_congestion_accuracy = _derived_congestion_accuracy(
        df, split["masks"]["test"], speed_centres
    )
    if verbose:
        print(f"  [derived] {len(segment_lengths)} segment lengths; "
              f"congestion-from-speed test accuracy="
              f"{None if derived_congestion_accuracy is None else round(derived_congestion_accuracy, 4)}")

    manifest = {
        "phase": 12,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models_root": "models/final",
        "feature_columns": list(feature_cols),
        "horizons": [int(h) for h in HORIZONS],
        "step_minutes": feature_contract.STEP_MINUTES,
        "current_models": current_models,
        "horizon_models": horizon_models,
        "accident_risk": accident,
        "congestion": {
            "method": "speed-nearest-centre (training medians)",
            "speed_centres": {k: round(v, 4) for k, v in speed_centres.items()},
            "derived_accuracy_test": derived_congestion_accuracy,
        },
        "segment_lengths_km": {k: round(v, 6) for k, v in sorted(segment_lengths.items())},
        "confidence": {
            "method": "regression: 1 - z*sigma/(|pred|+z*sigma); classification: class probability",
            "z": Z90,
            "interval": "90%",
            "sigma_source": "validation residual std (ddof=1)",
            "validated_by": "empirical coverage of the +/-z*sigma interval on the untouched test split",
        },
        "limitations": [
            "Future congestion labels do not exist; future congestion is derived from predicted speed.",
            "Accident risk has only a current-window target (no future accident labels).",
            "Regression confidence is an empirical residual-based heuristic, not a calibrated probability.",
            "Seasonal coverage of the dataset is January-May only.",
        ],
    }

    manifest_dir = models_root / "prediction"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(evaluate.round_floats(manifest), indent=2, default=str), encoding="utf-8"
    )
    manifest["manifest_path"] = str(manifest_path)
    manifest["runtime_seconds"] = round(time.time() - t_start, 1)
    if verbose:
        print(f"manifest -> {manifest_path}  ({manifest['runtime_seconds']}s)")
    return manifest


# ---------------------------------------------------------------------------
# Prediction engine
# ---------------------------------------------------------------------------
class PredictionEngine:
    """Load the selected + horizon models and produce structured predictions."""

    def __init__(
        self,
        *,
        models_root: Path | str | None = None,
        manifest_path: Path | str | None = None,
        load: bool = True,
    ) -> None:
        self.models_root = Path(models_root) if models_root is not None else MODELS_ROOT
        self.manifest_path = (
            Path(manifest_path) if manifest_path is not None
            else self.models_root / "prediction" / MANIFEST_FILENAME
        )

        self.manifest: dict = {}
        self.feature_columns: List[str] = []
        self.horizons: Tuple[int, ...] = HORIZONS
        self.segment_lengths: Dict[str, float] = {}
        self.speed_centres: Dict[str, float] = {}
        self.current: Dict[str, object] = {}
        self.horizon: Dict[str, object] = {}
        self.accident = None
        self.loaded = False

        if load:
            self.load()

    # -- loading ------------------------------------------------------------
    def load(self) -> "PredictionEngine":
        """Read the manifest and deserialise every referenced model."""
        if not self.manifest_path.is_file():
            raise ModelLoadError(
                f"prediction manifest not found: {self.manifest_path}. "
                f"Run `python -m src.prediction_engine` to build it."
            )
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive
            raise ModelLoadError(f"failed to read manifest '{self.manifest_path}': {exc}") from exc

        self.feature_columns = list(self.manifest.get("feature_columns", []))
        if not self.feature_columns:
            raise ModelLoadError("manifest contains no feature_columns")
        self.horizons = tuple(int(h) for h in self.manifest.get("horizons", HORIZONS))
        self.segment_lengths = {
            str(k): float(v) for k, v in self.manifest.get("segment_lengths_km", {}).items()
        }
        self.speed_centres = {
            str(k): float(v)
            for k, v in self.manifest.get("congestion", {}).get("speed_centres", {}).items()
        }

        self.current = {
            task: _load_joblib(self.models_root / info["file"])
            for task, info in self.manifest.get("current_models", {}).items()
        }
        self.horizon = {
            key: _load_joblib(self.models_root / info["file"])
            for key, info in self.manifest.get("horizon_models", {}).items()
        }
        accident_info = self.manifest.get("accident_risk", {})
        self.accident = _load_joblib(self.models_root / accident_info["file"])

        self.loaded = True
        return self

    # -- input handling -----------------------------------------------------
    @staticmethod
    def _as_row(row) -> pd.Series:
        if isinstance(row, pd.DataFrame):
            if len(row) != 1:
                raise MissingInputError(f"expected a single row, received {len(row)}")
            return row.iloc[0]
        if isinstance(row, pd.Series):
            return row
        if isinstance(row, Mapping):
            return pd.Series(dict(row))
        raise MissingInputError(f"unsupported input type: {type(row).__name__}")

    def _feature_frame(self, row) -> pd.DataFrame:
        row = self._as_row(row)
        missing = [c for c in self.feature_columns if c not in row.index]
        if missing:
            preview = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
            raise MissingFeatureError(
                f"input is missing {len(missing)} required feature(s): {preview}"
            )
        return pd.DataFrame([{c: row[c] for c in self.feature_columns}])

    # -- confidence & travel time ------------------------------------------
    def _sigma(self, key: str) -> float:
        if key in self.manifest.get("horizon_models", {}):
            return float(self.manifest["horizon_models"][key].get("sigma") or 0.0)
        if key in self.manifest.get("current_models", {}):
            return float(self.manifest["current_models"][key].get("sigma") or 0.0)
        return 0.0

    @staticmethod
    def regression_confidence(prediction: float, sigma: float) -> float:
        """Empirical confidence in ``[0, 1]`` from a residual standard deviation."""
        prediction = float(prediction)
        sigma = float(sigma)
        if not np.isfinite(prediction):
            return 0.0
        if not np.isfinite(sigma) or sigma <= 0:
            return 1.0
        half_width = Z90 * sigma
        confidence = 1.0 - half_width / (abs(prediction) + half_width)
        return float(min(1.0, max(0.0, confidence)))

    def travel_time_minutes(self, road_id: Optional[str], speed: float) -> Optional[float]:
        """Estimated travel time (minutes) from the road length and speed."""
        if road_id is None:
            return None
        length = self.segment_lengths.get(str(road_id))
        speed = float(speed)
        if length is None or not np.isfinite(speed) or speed <= 0:
            return None
        return float(length / speed * 60.0)

    # -- predictions --------------------------------------------------------
    def predict_current(self, row, *, road_id: Optional[str] = None) -> dict:
        """Predict the current-window state (volume, speed, congestion, risk)."""
        X = self._feature_frame(row)

        volume = float(self.current["traffic_volume"].predict(X)[0])
        speed = float(self.current["avg_speed"].predict(X)[0])

        clf = self.current["congestion"]
        proba = np.asarray(clf.predict_proba(X), dtype=float)[0]
        classes = [int(c) for c in clf.classes_]
        best = int(np.argmax(proba))
        level = classes[best]

        p_accident = float(np.asarray(self.accident.predict_proba(X), dtype=float)[0, 1])

        return {
            "traffic_volume": volume,
            "traffic_volume_confidence": self.regression_confidence(volume, self._sigma("traffic_volume")),
            "avg_speed": speed,
            "avg_speed_confidence": self.regression_confidence(speed, self._sigma("avg_speed")),
            "travel_time_min": self.travel_time_minutes(road_id, speed),
            "congestion_level": level,
            "congestion_label": ml_models.CONGESTION_ORDER[level],
            "congestion_probabilities": {
                ml_models.CONGESTION_ORDER[c]: float(p) for c, p in zip(classes, proba)
            },
            "congestion_confidence": float(proba[best]),
            "accident_risk_probability": p_accident,
            "accident_risk_flag": bool(p_accident >= ACCIDENT_RISK_THRESHOLD),
            "accident_risk_confidence": float(max(p_accident, 1.0 - p_accident)),
        }

    def predict_horizon(self, row, horizon: int, *, road_id: Optional[str] = None) -> dict:
        """Predict volume/speed/congestion/travel-time ``horizon`` minutes ahead."""
        horizon = int(horizon)
        if horizon not in self.horizons:
            raise MissingInputError(f"unsupported horizon {horizon}; expected one of {self.horizons}")

        X = self._feature_frame(row)
        vol_key = horizon_key("traffic_volume", horizon)
        spd_key = horizon_key("avg_speed", horizon)

        volume = float(self.horizon[vol_key].predict(X)[0])
        speed = float(self.horizon[spd_key].predict(X)[0])

        if self.speed_centres:
            label, level = congestion_from_speed(speed, self.speed_centres)
        else:  # pragma: no cover - only if centres are absent
            label, level = None, None

        return {
            "horizon_minutes": horizon,
            "traffic_volume": volume,
            "traffic_volume_confidence": self.regression_confidence(volume, self._sigma(vol_key)),
            "avg_speed": speed,
            "avg_speed_confidence": self.regression_confidence(speed, self._sigma(spd_key)),
            "travel_time_min": self.travel_time_minutes(road_id, speed),
            "congestion_level": level,
            "congestion_label": label,
            "congestion_derived": True,
        }

    def predict(self, row, *, road_id: Optional[str] = None, timestamp=None) -> dict:
        """Full structured prediction: current state plus every forecast horizon."""
        row_series = self._as_row(row)
        resolved_road = road_id if road_id is not None else row_series.get("road_id")
        if resolved_road is None:
            raise MissingInputError("road_id is required (pass explicitly or include it in the row)")
        resolved_ts = timestamp if timestamp is not None else row_series.get("timestamp")

        current = self.predict_current(row_series, road_id=resolved_road)
        horizons = {
            str(h): self.predict_horizon(row_series, h, road_id=resolved_road)
            for h in self.horizons
        }
        return {
            "road_id": str(resolved_road),
            "timestamp": None if resolved_ts is None else str(resolved_ts),
            "segment_length_km": self.segment_lengths.get(str(resolved_road)),
            "horizon_order": [int(h) for h in self.horizons],
            "current": current,
            "horizons": horizons,
        }

    def predict_all(self, df: pd.DataFrame, *, horizon: Optional[int] = None) -> Dict[str, dict]:
        """Predict for every road segment using its latest row in ``df``."""
        if "road_id" not in df.columns:
            raise MissingInputError("input frame has no 'road_id' column")
        ordered = df
        if "timestamp" in df.columns:
            ordered = df.assign(_fc_ts=pd.to_datetime(df["timestamp"], errors="coerce"))
            ordered = ordered.sort_values("_fc_ts")
        latest = ordered.groupby("road_id", sort=True).tail(1)

        results: Dict[str, dict] = {}
        for _, row in latest.iterrows():
            results[str(row["road_id"])] = self.predict(row, road_id=str(row["road_id"]))
        return results

    # -- introspection ------------------------------------------------------
    def model_info(self) -> dict:
        """Human-readable description of the loaded models (for the dashboard)."""
        return {
            "models_root": str(self.models_root),
            "manifest": str(self.manifest_path),
            "horizons": [int(h) for h in self.horizons],
            "current_models": sorted(self.current),
            "horizon_models": sorted(self.horizon),
            "accident_risk_model": self.accident is not None,
            "n_segments": len(self.segment_lengths),
            "congestion_speed_centres": dict(self.speed_centres),
            "confidence": dict(self.manifest.get("confidence", {})),
            "generated_at": self.manifest.get("generated_at"),
        }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    """Build the horizon/accident models and the prediction-engine manifest."""
    manifest = build_engine_assets()
    print("accident risk:", {k: manifest["accident_risk"][k]
                             for k in ("roc_auc_val", "roc_auc_test")})
    print("horizon models:", len(manifest["horizon_models"]))
    print("segments:", len(manifest["segment_lengths_km"]))
    print("manifest ->", manifest["manifest_path"])


if __name__ == "__main__":
    main()
