"""FlowCast - Phase 5: feature engineering.

Transforms the Phase 4 integrated dataset
(``data/processed/flowcast_integrated.csv``) into a machine-learning-ready
feature dataset (``data/processed/flowcast_features.csv``).

Scope boundaries (Phase 5):

* No model training and no evaluation.
* No dashboard work.
* No modification of previous-phase datasets (integrated input is read-only).
* No fabricated values and no target labels invented from thin air.

Leakage-safety design
---------------------

A row is anchored at timestamp ``t``. Every engineered feature uses only
information available at prediction time:

* **Exogenous context at ``t``** - calendar and time features are known in
  advance; weather is an observation at ``t`` (independent of traffic).
* **Traffic history strictly before ``t``** - lag features are ``t-30 ... t-120``
  and rolling means are computed on ``shift(1)`` so the value at ``t`` is never
  used as an input.

Targets are the traffic state **at ``t``** and **at ``t+30/60/90/120`` minutes**;
no target column appears among the input features.

Time alignment
--------------

Traffic is logged every 30 minutes but the integrated data has isolated gaps
(sensor outages). Lag / rolling / future-target calculations are therefore
computed on a **complete 30-minute grid per road** and then restricted back to
the observed rows, so a lag is always exactly one 30-minute step and future
targets are always exactly 30/60/90/120 minutes ahead. Calculations never cross
a road boundary (all operations are grouped by ``road_id``).

Typical use::

    from src.features import engineer_features, save_features

    df = engineer_features()
    save_features(df)   # -> data/processed/flowcast_features.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Allow ``python src/features.py`` as well as ``python -m src.features``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
INTEGRATED_FILENAME: str = "flowcast_integrated.csv"
FEATURES_FILENAME: str = "flowcast_features.csv"

STEP_MINUTES: int = 30                      # traffic logging cadence
LAG_STEPS: Tuple[int, ...] = (1, 2, 3, 4)   # 30/60/90/120-minute lags
ROLLING_WINDOWS: Tuple[int, ...] = (3, 6, 12)
FUTURE_HORIZONS: Tuple[int, ...] = (30, 60, 90, 120)  # minutes ahead

# Lag/rolling source measurement columns.
LAG_SOURCES: Tuple[str, ...] = ("traffic_volume", "avg_speed", "occupancy")

# Peak-hour definitions (documented, domain-standard).
MORNING_PEAK_HOURS: Tuple[int, ...] = (7, 8, 9)      # 07:00-09:59
EVENING_PEAK_HOURS: Tuple[int, ...] = (16, 17, 18, 19)  # 16:00-19:59

# Weather categorical vocabulary and low-visibility threshold (metres).
WEATHER_CATEGORIES: Tuple[str, ...] = ("Clear", "Cloudy", "Rain", "Fog")
LOW_VISIBILITY_THRESHOLD: float = 2000.0

# Accident-risk target is defined from the raw accident counter.
ACCIDENT_COUNT_COLUMN: str = "accident_count"

# ---------------------------------------------------------------------------
# Column groupings (used for the feature/target separation contract)
# ---------------------------------------------------------------------------
TIME_FEATURES: Tuple[str, ...] = (
    "hour",
    "minute",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_morning_peak",
    "is_evening_peak",
    "is_peak_hour",
)
CYCLICAL_FEATURES: Tuple[str, ...] = ("hour_sin", "hour_cos", "day_sin", "day_cos")
LAG_FEATURES: Tuple[str, ...] = tuple(
    f"{col}_lag_{k}" for col in LAG_SOURCES for k in LAG_STEPS
)
ROLLING_FEATURES: Tuple[str, ...] = (
    "traffic_volume_rolling_mean_3",
    "traffic_volume_rolling_mean_6",
    "traffic_volume_rolling_mean_12",
    "avg_speed_rolling_mean_3",
    "occupancy_rolling_mean_3",
)
WEATHER_FEATURES: Tuple[str, ...] = (
    "temperature",
    "rainfall",
    "visibility",
    "weather_clear",
    "weather_cloudy",
    "weather_rain",
    "weather_fog",
    "is_rainy",
    "is_foggy",
    "is_low_visibility",
)
CALENDAR_FEATURES: Tuple[str, ...] = (
    "public_holiday",
    "event_flag",
    "roadwork_flag",
    "is_special_day",
)
STATIC_FEATURES: Tuple[str, ...] = (
    "latitude",
    "longitude",
    "road_capacity",
    "signal_timing",
)

CURRENT_TARGETS: Tuple[str, ...] = (
    "target_traffic_volume",
    "target_avg_speed",
    "target_congestion_level",
    "target_accident_risk",
)
FUTURE_TARGETS: Tuple[str, ...] = tuple(
    f"target_{col}_{h}min"
    for col in ("traffic_volume", "avg_speed")
    for h in FUTURE_HORIZONS
)
TARGET_COLUMNS: Tuple[str, ...] = CURRENT_TARGETS + FUTURE_TARGETS

FEATURE_COLUMNS: Tuple[str, ...] = (
    TIME_FEATURES
    + CYCLICAL_FEATURES
    + LAG_FEATURES
    + ROLLING_FEATURES
    + WEATHER_FEATURES
    + CALENDAR_FEATURES
    + STATIC_FEATURES
)

# Columns intentionally excluded from the model feature matrix.
EXCLUDED_FEATURES: Dict[str, str] = {
    "road_id": "identifier (categorical key, not a numeric feature)",
    "road_name": "identifier / free text",
    "date": "raw date string (superseded by time features + timestamp)",
    "time": "raw time string (superseded by time features)",
    "timestamp": "chronological key, not a feature",
    "weather_hour": "join key from Phase 4",
    "station_id": "duplicate of weather_station_id (join evidence)",
    "weather_station_id": "identifier",
    "weather_condition": "raw category (one-hot encoded into weather_*)",
    "weather_condition_raw": "pre-standardisation category (audit only)",
    "vehicle_type_dist": "raw JSON string (non-numeric)",
    "veh_2W": "present-window composition (time-varying reading, not history)",
    "veh_Car": "present-window composition",
    "veh_LCV": "present-window composition",
    "veh_HCV": "present-window composition",
    "vehicle_count": "duplicate of traffic_volume (identical values)",
    "traffic_volume": "present-window target source (history captured by lags)",
    "avg_speed": "present-window target source (history captured by lags)",
    "occupancy": "present-window reading (history captured by lags)",
    "congestion_level": "present-window classification target",
    "travel_time": "present-window target (derived from volume/speed)",
    "accident_count": "raw target source (encoded as target_accident_risk)",
}

QC_PREFIX = "qc_"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_integrated(
    processed_dir: Path | str = PROCESSED_DIR,
    filename: str = INTEGRATED_FILENAME,
) -> pd.DataFrame:
    """Load the Phase 4 integrated dataset (read-only)."""
    path = Path(processed_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Integrated dataset not found: {path}. Run Phase 4 (python src/integrate.py) first."
        )
    return pd.read_csv(path, low_memory=False)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def build_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a chronological ``timestamp`` column added."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(
        out["date"].astype(str) + " " + out["time"].astype(str), errors="coerce"
    )
    return out


def get_feature_columns() -> List[str]:
    """Return the ordered list of model input feature columns."""
    return list(FEATURE_COLUMNS)


def get_target_columns() -> List[str]:
    """Return the ordered list of target columns."""
    return list(TARGET_COLUMNS)


def validate_input(df: pd.DataFrame) -> dict:
    """Validate the integrated input: dimensions and duplicate road/timestamp keys."""
    duplicate_keys = 0
    if {"road_id", "timestamp"}.issubset(df.columns):
        duplicate_keys = int(df.duplicated(subset=["road_id", "timestamp"]).sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "roads": int(df["road_id"].nunique()) if "road_id" in df.columns else None,
        "duplicate_road_timestamp": duplicate_keys,
        "unparsed_timestamps": (
            int(df["timestamp"].isna().sum()) if "timestamp" in df.columns else None
        ),
    }


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-derived time features from ``timestamp``."""
    out = df.copy()
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour.astype(int)
    out["minute"] = ts.dt.minute.astype(int)
    out["day_of_week"] = ts.dt.day_of_week.astype(int)   # Monday=0 .. Sunday=6
    out["day_of_month"] = ts.dt.day.astype(int)
    out["month"] = ts.dt.month.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_morning_peak"] = out["hour"].isin(MORNING_PEAK_HOURS).astype(int)
    out["is_evening_peak"] = out["hour"].isin(EVENING_PEAK_HOURS).astype(int)
    out["is_peak_hour"] = (
        (out["is_morning_peak"] == 1) | (out["is_evening_peak"] == 1)
    ).astype(int)
    return out


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical (sin/cos) encodings of hour-of-day and day-of-week."""
    out = df.copy()
    hour_frac = out["hour"] + out["minute"] / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)
    out["day_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["day_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    return out


# ---------------------------------------------------------------------------
# Weather features
# ---------------------------------------------------------------------------
def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the weather category and add weather indicators."""
    out = df.copy()
    for category in WEATHER_CATEGORIES:
        out[f"weather_{category.lower()}"] = (
            out["weather_condition"] == category
        ).astype(int)
    out["is_rainy"] = (out["weather_condition"] == "Rain").astype(int)
    out["is_foggy"] = (out["weather_condition"] == "Fog").astype(int)
    out["is_low_visibility"] = (
        out["visibility"] < LOW_VISIBILITY_THRESHOLD
    ).astype(int)
    return out


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_special_day`` from the calendar flags.

    ``holiday_name`` / ``event_name`` are deliberately never used as features,
    so their structural nulls are never treated as missing numerical values.
    """
    out = df.copy()
    out["is_special_day"] = (
        (out["public_holiday"] == 1)
        | (out["event_flag"] == 1)
        | (out["roadwork_flag"] == 1)
    ).astype(int)
    return out


# ---------------------------------------------------------------------------
# Sequential features (lags, rollings, future targets) on a per-road grid
# ---------------------------------------------------------------------------
def _shifted_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean of the ``window`` values strictly *before* each point."""
    return series.shift(1).rolling(window).mean()


def add_sequential_features(
    df: pd.DataFrame,
    step_minutes: int = STEP_MINUTES,
) -> Tuple[pd.DataFrame, dict]:
    """Generate per-road lag, rolling and future-target columns.

    A complete ``step_minutes`` grid is built per road, the sequential values are
    computed on that grid (so every lag / lead is exactly one 30-minute step and
    never crosses a road boundary), and the frame is then restricted back to the
    originally observed rows.

    Returns:
        ``(frame, stats)`` where ``frame`` has the new columns for the observed
        rows and ``stats`` records grid/observed counts.
    """
    work = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

    roads = sorted(work["road_id"].unique().tolist())
    t_min, t_max = work["timestamp"].min(), work["timestamp"].max()
    full_range = pd.date_range(t_min, t_max, freq=f"{step_minutes}min")
    grid_index = pd.MultiIndex.from_product(
        [roads, full_range], names=["road_id", "timestamp"]
    )

    # ``observed``/``grid`` are indexed by (road_id, timestamp); the grid adds the
    # missing 30-minute cells (all-NaN) purely for positional alignment.
    observed = work.set_index(["road_id", "timestamp"])
    grid = observed.reindex(grid_index)
    present_mask = grid.index.isin(observed.index)
    grouped = grid.groupby(level="road_id")

    # Engineered values are collected in their own frame so the observed rows keep
    # their original dtypes (the grid's NaN filler would otherwise upcast every
    # integer / flag column to float).
    seq = pd.DataFrame(index=grid_index)

    # --- Lag features (strictly past values, per road) -------------------
    for col in LAG_SOURCES:
        for k in LAG_STEPS:
            seq[f"{col}_lag_{k}"] = grouped[col].shift(k)

    # --- Rolling features (shift(1) so the current value is never used) --
    for window in ROLLING_WINDOWS:
        seq[f"traffic_volume_rolling_mean_{window}"] = grouped[
            "traffic_volume"
        ].transform(lambda s, w=window: _shifted_rolling_mean(s, w))
    seq["avg_speed_rolling_mean_3"] = grouped["avg_speed"].transform(
        lambda s: _shifted_rolling_mean(s, 3)
    )
    seq["occupancy_rolling_mean_3"] = grouped["occupancy"].transform(
        lambda s: _shifted_rolling_mean(s, 3)
    )

    # --- Future targets (per road, never crossing a road boundary) -------
    for horizon, lead in zip(FUTURE_HORIZONS, LAG_STEPS):
        seq[f"target_traffic_volume_{horizon}min"] = grouped["traffic_volume"].shift(-lead)
        seq[f"target_avg_speed_{horizon}min"] = grouped["avg_speed"].shift(-lead)

    stats = {
        "grid_rows": int(len(grid)),
        "observed_rows": int(present_mask.sum()),
        "grid_points_added_for_alignment": int(len(grid)) - int(len(work)),
    }

    out = observed.join(seq.loc[present_mask]).reset_index()
    return out, stats


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def add_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Add the current-value target columns (incl. the accident-risk label)."""
    out = df.copy()
    out["target_traffic_volume"] = out["traffic_volume"]
    out["target_avg_speed"] = out["avg_speed"]
    out["target_congestion_level"] = out["congestion_level"]

    accident = out[ACCIDENT_COUNT_COLUMN]
    out["target_accident_risk"] = (accident > 0).astype(int)

    stats = {
        "accident_risk_definition": "1 if accident_count > 0 else 0",
        "accident_risk_positive": int((out["target_accident_risk"] == 1).sum()),
        "accident_risk_negative": int((out["target_accident_risk"] == 0).sum()),
        "accident_count_max": int(accident.max()) if accident.notna().any() else None,
        "accident_count_missing": int(accident.isna().sum()),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Run the full Phase 5 feature pipeline on an integrated frame.

    Returns:
        ``(features, stats)`` where ``features`` is the engineered dataset and
        ``stats`` holds dimension, validation and target statistics.
    """
    stats: dict = {}

    df = build_timestamp(df)
    stats["input"] = validate_input(df)
    input_columns = int(df.shape[1]) - 1  # exclude the new timestamp column

    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_weather_features(df)
    df = add_calendar_features(df)
    df, seq_stats = add_sequential_features(df)
    df, target_stats = add_targets(df)

    stats["sequential"] = seq_stats
    stats["targets"] = target_stats
    stats["input_columns_integrated"] = input_columns
    stats["output_columns"] = int(df.shape[1])
    stats["engineered_columns_added"] = int(df.shape[1]) - input_columns
    stats["output_rows"] = int(df.shape[0])
    stats["feature_columns"] = get_feature_columns()
    stats["target_columns"] = get_target_columns()
    return df, stats


def validate_features(features: pd.DataFrame, integrated: pd.DataFrame) -> dict:
    """Validate the engineered output against the integrated input."""
    validation: dict = {
        "rows_preserved": bool(len(features) == len(integrated)),
        "input_rows": int(len(integrated)),
        "output_rows": int(len(features)),
        "duplicate_road_timestamp": int(
            features.duplicated(subset=["road_id", "timestamp"]).sum()
        ),
    }
    missing_features = [c for c in FEATURE_COLUMNS if c not in features.columns]
    missing_targets = [c for c in TARGET_COLUMNS if c not in features.columns]
    validation["missing_feature_columns"] = missing_features
    validation["missing_target_columns"] = missing_targets

    overlap = sorted(set(FEATURE_COLUMNS) & set(TARGET_COLUMNS))
    validation["feature_target_overlap"] = overlap

    missing = features[list(FEATURE_COLUMNS)].isna().sum()
    validation["feature_missing"] = {
        "total": int(missing.sum()),
        "columns": {c: int(n) for c, n in missing.items() if n > 0},
    }
    target_missing = features[list(TARGET_COLUMNS)].isna().sum()
    validation["target_missing"] = {
        "total": int(target_missing.sum()),
        "columns": {c: int(n) for c, n in target_missing.items() if n > 0},
    }
    return validation


def save_features(
    df: pd.DataFrame,
    processed_dir: Path | str = PROCESSED_DIR,
    filename: str = FEATURES_FILENAME,
) -> Path:
    """Write the engineered dataset to ``data/processed`` and return its path."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / filename
    df.to_csv(path, index=False)
    return path


def main() -> None:
    """Engineer features from the integrated dataset, write output, print stats."""
    integrated = load_integrated()
    features, stats = engineer_features(integrated)
    stats["validation"] = validate_features(features, integrated)
    path = save_features(features)

    print(f"wrote {path}")
    print(f"rows={len(features):,}  cols={features.shape[1]}")
    print(
        f"input columns: {stats['input_columns_integrated']}  ->  "
        f"output columns: {stats['output_columns']}  "
        f"(+{stats['engineered_columns_added']})"
    )
    print(
        f"features: {len(stats['feature_columns'])}  "
        f"targets: {len(stats['target_columns'])}  "
        f"overlap: {stats['validation']['feature_target_overlap'] or 'none'}"
    )
    print(
        f"accident risk: {stats['targets']['accident_risk_definition']} -> "
        f"positive={stats['targets']['accident_risk_positive']:,} "
        f"({stats['targets']['accident_risk_positive'] / len(features):.4%})"
    )
    print(f"rows preserved: {stats['validation']['rows_preserved']}")
    print(f"duplicate (road_id, timestamp): {stats['validation']['duplicate_road_timestamp']}")
    print()
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
