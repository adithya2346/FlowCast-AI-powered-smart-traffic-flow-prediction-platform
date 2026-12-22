"""FlowCast - Phase 3: data cleaning and preprocessing.

Loads the three raw source tables, applies documented cleaning operations and
writes analysis-ready CSVs to ``data/interim``. Raw files are never modified.

Scope boundaries (Phase 3):

* No dataset merging.
* No feature engineering beyond parsing the existing ``vehicle_type_dist``
  field and normalising the existing ``weather_condition`` field.
* No ML training.

Cleaning decisions (see ``reports/data_quality.md`` for the full rationale):

* **Duplicates** - traffic rows duplicating on (road_id, date, time) were
  inspected: every group is an exact 2-row copy, so one row per key is kept.
* **Missing values** - traffic sensor metrics are *not* imputed: their
  missingness is systematic (whole-row sensor outages / unlabelled windows),
  so imputing would fabricate measurements. Weather temperature and visibility
  are imputed by per-station time-ordered interpolation (weather is strongly
  autocorrelated) with a station-median fallback. Calendar name columns are
  left null because those nulls are structural.
* **Invalid measurements** - negative volume, speed > 200 km/h and
  occupancy > 100 % are marked missing (the true value is unknown) and flagged.
* **Provenance** - ``qc_*`` boolean flag columns preserve the audit trail of
  every missing / invalid / imputed value.

Typical use::

    from src.clean import clean_all, write_cleaned

    frames, stats = clean_all()      # {'traffic': df, ...}, {.., 'stats': {...}}
    write_cleaned(frames)            # -> data/interim/*_cleaned.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Allow ``python src/clean.py`` as well as ``python -m src.clean``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest import load_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INTERIM_DIR: Path = PROJECT_ROOT / "data" / "interim"

# Physical plausibility bounds.
MAX_PLAUSIBLE_SPEED_KMH: float = 200.0
MAX_PLAUSIBLE_OCCUPANCY_PCT: float = 100.0

TRAFFIC_KEY: Tuple[str, ...] = ("road_id", "date", "time")

# Canonical weather vocabulary and the raw -> canonical mapping.
WEATHER_CATEGORIES: Tuple[str, ...] = ("Clear", "Cloudy", "Rain", "Fog")
WEATHER_CONDITION_MAP: Dict[str, str] = {
    "clear": "Clear",
    "cloudy": "Cloudy",
    "overcast": "Cloudy",  # heavily clouded sky -> Cloudy (raw value preserved)
    "rain": "Rain",
    "rainy": "Rain",
    "fog": "Fog",
    "foggy": "Fog",
}

# Vehicle distribution keys expected inside vehicle_type_dist.
VEHICLE_TYPES: Tuple[str, ...] = ("2W", "Car", "LCV", "HCV")


# ---------------------------------------------------------------------------
# Traffic
# ---------------------------------------------------------------------------
def standardize_datetime(df: pd.DataFrame, date_format: str) -> Tuple[pd.DataFrame, int]:
    """Parse ``date`` to ISO ``YYYY-MM-DD`` and normalise ``time`` to ``HH:MM``.

    Args:
        df: Frame with ``date`` and ``time`` string columns.
        date_format: ``strptime`` format of the source date column.

    Returns:
        ``(df, n_parse_errors)`` where ``n_parse_errors`` counts dates that
        could not be parsed (left as NaT, flagged by the caller).
    """
    out = df.copy()
    parsed = pd.to_datetime(out["date"], format=date_format, errors="coerce")
    n_errors = int(parsed.isna().sum())
    out["date"] = parsed.dt.strftime("%Y-%m-%d")
    # Normalise time to zero-padded HH:MM where the column exists and parses.
    if "time" in out.columns:
        time_parsed = pd.to_datetime(out["time"], format="%H:%M", errors="coerce")
        out["time"] = time_parsed.dt.strftime("%H:%M").fillna(out["time"])
    return out, n_errors


def parse_vehicle_type_dist(series: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Safely parse the ``vehicle_type_dist`` JSON string column.

    Uses :func:`json.loads` (never ``eval``). Malformed values yield NaN for
    every component and are flagged.

    Returns:
        ``(components, ok)`` where ``components`` has one column per vehicle
        type and ``ok`` is a boolean Series (True = parsed successfully).
    """
    records: List[Dict[str, float]] = []
    ok: List[bool] = []
    for value in series:
        parsed_ok = False
        row: Dict[str, float] = {f"veh_{k}": np.nan for k in VEHICLE_TYPES}
        if isinstance(value, str) and value.strip():
            try:
                obj = json.loads(value)
            except (ValueError, TypeError):
                obj = None
            if isinstance(obj, dict):
                parsed_ok = True
                for key in VEHICLE_TYPES:
                    raw = obj.get(key)
                    try:
                        row[f"veh_{key}"] = float(raw)
                    except (TypeError, ValueError):
                        row[f"veh_{key}"] = np.nan
                        parsed_ok = False
        records.append(row)
        ok.append(parsed_ok)
    return pd.DataFrame(records, index=series.index), pd.Series(ok, index=series.index)


def clean_traffic(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Clean the traffic sensor log.

    Steps: de-duplicate, standardise date/time, mark invalid measurements as
    missing, add provenance flags, and parse ``vehicle_type_dist``.
    """
    rows_before = int(len(df))
    stats: dict = {"rows_before": rows_before}

    # --- 1. Duplicate handling -------------------------------------------
    dup_mask = df.duplicated(subset=list(TRAFFIC_KEY), keep="first")
    stats["duplicate_rows_removed"] = int(dup_mask.sum())
    stats["duplicate_full_rows_removed"] = int(df.duplicated().sum())
    out = df.loc[~dup_mask].copy()

    # --- 2. Date / time standardisation ----------------------------------
    out, date_errors = standardize_datetime(out, "%Y-%m-%d")
    stats["date_parse_errors"] = date_errors

    # --- 3. Provenance / missing-value indicators ------------------------
    out["qc_volume_missing"] = out["traffic_volume"].isna().astype(int)
    out["qc_speed_missing"] = out["avg_speed"].isna().astype(int)
    out["qc_occupancy_missing"] = out["occupancy"].isna().astype(int)
    out["qc_congestion_missing"] = out["congestion_level"].isna().astype(int)

    # --- 4. Invalid measurements -> missing (audited) --------------------
    invalid_vol = out["traffic_volume"] < 0
    invalid_spd = out["avg_speed"] > MAX_PLAUSIBLE_SPEED_KMH
    invalid_occ = out["occupancy"] > MAX_PLAUSIBLE_OCCUPANCY_PCT
    out["qc_volume_invalid"] = invalid_vol.astype(int)
    out["qc_speed_invalid"] = invalid_spd.astype(int)
    out["qc_occupancy_invalid"] = invalid_occ.astype(int)
    stats["invalid_negative_volume"] = int(invalid_vol.sum())
    stats["invalid_speed_over_200"] = int(invalid_spd.sum())
    stats["invalid_occupancy_over_100"] = int(invalid_occ.sum())
    stats["invalid_rows_any"] = int((invalid_vol | invalid_spd | invalid_occ).sum())

    out.loc[invalid_vol, "traffic_volume"] = np.nan
    out.loc[invalid_spd, "avg_speed"] = np.nan
    out.loc[invalid_occ, "occupancy"] = np.nan

    # --- 5. NO imputation of sensor metrics ------------------------------
    # Missingness is systematic (sensor outages / unlabelled windows), so the
    # values are retained as missing and flagged rather than fabricated.
    stats["missing_volume_after"] = int(out["traffic_volume"].isna().sum())
    stats["missing_speed_after"] = int(out["avg_speed"].isna().sum())
    stats["missing_occupancy_after"] = int(out["occupancy"].isna().sum())
    stats["missing_congestion_after"] = int(out["congestion_level"].isna().sum())
    stats["sensor_outage_rows"] = int(
        (out["qc_volume_missing"] & out["qc_speed_missing"] & out["qc_occupancy_missing"]).sum()
    )

    # --- 6. Vehicle distribution parsing ---------------------------------
    components, ok = parse_vehicle_type_dist(out["vehicle_type_dist"])
    stats["vehicle_dist_parsed"] = int(ok.sum())
    stats["vehicle_dist_failed"] = int((~ok).sum())
    for col in components.columns:
        out[col] = components[col].to_numpy()
    out["qc_vehicle_dist_parsed"] = ok.astype(int).to_numpy()

    # --- 7. Final integrity checks ---------------------------------------
    stats["rows_after"] = int(len(out))
    stats["duplicate_keys_remaining"] = int(
        out.duplicated(subset=list(TRAFFIC_KEY)).sum()
    )
    return out, stats


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def standardize_weather_condition(series: pd.Series) -> Tuple[pd.Series, dict]:
    """Map raw ``weather_condition`` values to the canonical vocabulary.

    Values are stripped and lower-cased before lookup. Unmapped values are
    reported and returned unchanged so no information is silently dropped.
    """
    normalised = series.astype("string").str.strip().str.lower()
    mapped = normalised.map(WEATHER_CONDITION_MAP)
    unmapped_mask = normalised.notna() & mapped.isna()
    mapping_counts = (
        series.astype("string").str.strip().value_counts(dropna=False).to_dict()
    )
    stats = {
        "raw_value_counts": {str(k): int(v) for k, v in mapping_counts.items()},
        "unmapped_values": sorted(
            {str(v) for v in series[unmapped_mask].dropna().unique()}
        ),
        "unmapped_count": int(unmapped_mask.sum()),
    }
    # Keep any unmapped value visible rather than nulling it.
    mapped = mapped.where(~unmapped_mask, series)
    return mapped.astype("object"), stats


def clean_weather(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Clean the weather observations table.

    Standardises dates (DD/MM/YYYY), condition categories, and imputes
    ``temperature`` / ``visibility`` by per-station time-ordered interpolation.
    """
    stats: dict = {"rows_before": int(len(df)), "rows_after": int(len(df))}
    out = df.copy()

    # --- Date / time ------------------------------------------------------
    out, date_errors = standardize_datetime(out, "%d/%m/%Y")
    stats["date_parse_errors"] = date_errors

    # --- Weather condition standardisation --------------------------------
    out["weather_condition_raw"] = out["weather_condition"]
    standardised, map_stats = standardize_weather_condition(out["weather_condition"])
    out["weather_condition"] = standardised
    stats["condition_mapping"] = map_stats
    stats["condition_standardised_counts"] = {
        str(k): int(v)
        for k, v in out["weather_condition"].value_counts(dropna=False).items()
    }

    # --- Imputation: per-station interpolation (time-ordered) -------------
    out = out.sort_values(["station_id", "date", "time"]).reset_index(drop=True)
    for col in ("temperature", "visibility"):
        before_missing = out[col].isna()
        stats[f"{col}_missing_before"] = int(before_missing.sum())
        interpolated = out.groupby("station_id")[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        # Fallback for any residual gap: station median, then global median.
        station_median = out.groupby("station_id")[col].transform("median")
        interpolated = interpolated.fillna(station_median).fillna(out[col].median())
        out[col] = interpolated
        out[f"qc_{col}_imputed"] = before_missing.astype(int)
        stats[f"{col}_imputed"] = int(before_missing.sum())
        stats[f"{col}_missing_after"] = int(out[col].isna().sum())

    return out, stats


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def clean_calendar(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Clean the calendar events table.

    Only the date is standardised. ``holiday_name`` / ``event_name`` nulls are
    **structural** (present only when the matching flag is set) and are kept.
    """
    stats: dict = {"rows_before": int(len(df)), "rows_after": int(len(df))}
    out = df.copy()

    out, date_errors = standardize_datetime(out, "%Y-%m-%d")
    stats["date_parse_errors"] = date_errors

    for col in ("public_holiday", "event_flag", "roadwork_flag"):
        out[col] = out[col].astype(int)

    stats["structural_null_holiday_name"] = int(out["holiday_name"].isna().sum())
    stats["structural_null_event_name"] = int(out["event_name"].isna().sum())
    stats["flag_totals"] = {
        "public_holiday": int(out["public_holiday"].sum()),
        "event_flag": int(out["event_flag"].sum()),
        "roadwork_flag": int(out["roadwork_flag"].sum()),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def clean_all(raw_dir: Path | str | None = None) -> Tuple[Dict[str, pd.DataFrame], dict]:
    """Load and clean every dataset.

    Returns:
        ``(frames, stats)`` where ``frames`` maps dataset name to a cleaned
        DataFrame and ``stats`` holds per-dataset cleaning statistics.
    """
    load_kwargs = {} if raw_dir is None else {"raw_dir": raw_dir}
    traffic, traffic_stats = clean_traffic(load_dataset("traffic_sensor_log", **load_kwargs))
    weather, weather_stats = clean_weather(load_dataset("weather_observations", **load_kwargs))
    calendar, calendar_stats = clean_calendar(load_dataset("calendar_events", **load_kwargs))

    frames = {"traffic": traffic, "weather": weather, "calendar": calendar}
    stats = {
        "traffic": traffic_stats,
        "weather": weather_stats,
        "calendar": calendar_stats,
    }
    return frames, stats


def write_cleaned(
    frames: Dict[str, pd.DataFrame], interim_dir: Path | str = INTERIM_DIR
) -> Dict[str, Path]:
    """Write cleaned frames to ``data/interim`` and return the written paths."""
    interim_dir = Path(interim_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name, frame in frames.items():
        path = interim_dir / f"{name}_cleaned.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    return paths


def main() -> None:
    """Clean all datasets, write outputs and print a summary of the run."""
    frames, stats = clean_all()
    paths = write_cleaned(frames)
    for name, path in paths.items():
        print(f"wrote {path}  rows={len(frames[name])}  cols={frames[name].shape[1]}")
    print()
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
