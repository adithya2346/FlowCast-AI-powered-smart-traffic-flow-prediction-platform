"""FlowCast - Phase 4: data integration.

Combines the three cleaned interim tables (traffic, weather, calendar) into a
single integrated traffic dataset while preserving data integrity.

Scope boundaries (Phase 4):

* No feature engineering and no ML training.
* No modification of raw or cleaned input files (they are opened read-only).
* No fabricated observations and no silent dropping of traffic records.

Integration design
------------------

1. **Traffic + weather** - traffic is logged every 30 minutes, weather hourly.
   The weather join key is the traffic time *floored to the containing hour*
   (``07:30`` -> ``07:00``), so each hourly weather observation is broadcast to
   its two corresponding 30-minute traffic windows. The join is keyed on
   ``weather_station_id = station_id``, ``date`` and the hourly window, and is
   validated as **many-to-one** so an unexpected many-to-many fan-out is
   impossible.
2. **Traffic + calendar** - a left merge on the standardised ``date`` column
   (validated many-to-one) preserves every traffic row, including dates with no
   holiday / event / roadwork. Calendar flag columns are only defaulted to ``0``
   where the absence of a calendar row has been verified to mean "no event".

Typical use::

    from src.integrate import integrate_all, save_integrated

    integrated, stats = integrate_all()
    save_integrated(integrated)   # -> data/processed/flowcast_integrated.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Allow ``python src/integrate.py`` as well as ``python -m src.integrate``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INTERIM_DIR: Path = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILENAME: str = "flowcast_integrated.csv"

# Cleaned interim tables produced by Phase 3 (src/clean.py).
CLEANED_FILES: Dict[str, str] = {
    "traffic": "traffic_cleaned.csv",
    "weather": "weather_cleaned.csv",
    "calendar": "calendar_cleaned.csv",
}

# Natural keys used to prove uniqueness / detect fan-out.
TRAFFIC_ROW_KEY: Tuple[str, ...] = ("road_id", "date", "time")
WEATHER_KEY: Tuple[str, ...] = ("station_id", "date", "time")
CALENDAR_KEY: Tuple[str, ...] = ("date",)

# Derived hourly key used to align 30-minute traffic windows with hourly weather.
WEATHER_HOUR_COL: str = "weather_hour"

# Calendar flag defaults: absence of a calendar row for a date means "no event",
# so the matching flags default to 0. Name columns remain null (structural).
CALENDAR_FLAG_DEFAULTS: Dict[str, int] = {
    "public_holiday": 0,
    "event_flag": 0,
    "roadwork_flag": 0,
}
CALENDAR_NAME_COLS: Tuple[str, ...] = ("holiday_name", "event_name")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_cleaned(interim_dir: Path | str = INTERIM_DIR) -> Dict[str, pd.DataFrame]:
    """Load the three cleaned interim datasets.

    Args:
        interim_dir: Directory holding the Phase 3 ``*_cleaned.csv`` files.

    Returns:
        Mapping of dataset name (``traffic`` / ``weather`` / ``calendar``) to
        DataFrame.

    Raises:
        FileNotFoundError: If any cleaned CSV is missing.
    """
    interim_dir = Path(interim_dir)
    frames: Dict[str, pd.DataFrame] = {}
    for name, filename in CLEANED_FILES.items():
        path = interim_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Cleaned dataset '{name}' not found: {path}. "
                f"Run Phase 3 (python src/clean.py) before integrating."
            )
        frames[name] = pd.read_csv(path, low_memory=False)
    return frames


# ---------------------------------------------------------------------------
# Join-key standardisation
# ---------------------------------------------------------------------------
def _standardize_date(series: pd.Series) -> pd.Series:
    """Normalise a date column to ISO ``YYYY-MM-DD`` strings (object dtype).

    Cleaned interim dates are already ISO (``YYYY-MM-DD``), so they are parsed
    with an explicit ISO format. This matters: parsing ISO values with
    ``format="mixed", dayfirst=True`` reinterprets them day-first and silently
    swaps day and month (``2025-01-02`` -> ``2025-02-01``). Any value that is
    not ISO falls back to day-first parsing to match the source convention
    (weather dates are ``DD/MM/YYYY``).
    """
    text = series.astype("string")
    iso_parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    dayfirst_parsed = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    parsed = iso_parsed.fillna(dayfirst_parsed)
    iso = parsed.dt.strftime("%Y-%m-%d")
    # Keep the original value visible for anything that failed to parse.
    return iso.fillna(series.astype("string")).astype("object")


def _standardize_time(series: pd.Series) -> pd.Series:
    """Normalise a ``HH:MM`` time column to zero-padded strings (object dtype)."""
    parsed = pd.to_datetime(series, format="%H:%M", errors="coerce")
    hhmm = parsed.dt.strftime("%H:%M")
    return hhmm.fillna(series.astype("string")).astype("object")


def _standardize_id(series: pd.Series) -> pd.Series:
    """Strip whitespace from an identifier column (object dtype)."""
    return series.astype("string").str.strip().astype("object")


def standardize_join_keys(
    traffic: pd.DataFrame,
    weather: pd.DataFrame,
    calendar: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Return copies of the three frames with canonical join-key columns.

    Dates become ISO ``YYYY-MM-DD``, times become ``HH:MM`` and station
    identifiers are whitespace-stripped, so the join keys compare reliably.
    Input frames are not modified.
    """
    t = traffic.copy()
    w = weather.copy()
    c = calendar.copy()

    for frame in (t, w, c):
        if "date" in frame.columns:
            frame["date"] = _standardize_date(frame["date"])
    for frame in (t, w):
        if "time" in frame.columns:
            frame["time"] = _standardize_time(frame["time"])
    if "weather_station_id" in t.columns:
        t["weather_station_id"] = _standardize_id(t["weather_station_id"])
    if "station_id" in w.columns:
        w["station_id"] = _standardize_id(w["station_id"])

    return {"traffic": t, "weather": w, "calendar": c}


def add_weather_hour(
    df: pd.DataFrame,
    time_col: str = "time",
    out_col: str = WEATHER_HOUR_COL,
) -> pd.DataFrame:
    """Add the containing-hour key (``HH:00``) derived from a ``HH:MM`` column.

    ``07:30`` and ``07:00`` both map to ``07:00``, so a 30-minute traffic window
    aligns with the hourly weather observation that covers it. The new column is
    inserted immediately after ``time_col`` for readability.
    """
    out = df.copy()
    parsed = pd.to_datetime(out[time_col], format="%H:%M", errors="coerce")
    floored = parsed.dt.strftime("%H:00").astype("object")
    fallback = (
        out[time_col].astype("string").str.slice(0, 2) + ":00"
    ).astype("object")
    hour = floored.fillna(fallback)
    hour = hour.where(out[time_col].notna())
    if out_col in out.columns:
        out = out.drop(columns=out_col)
    out.insert(out.columns.get_loc(time_col) + 1, out_col, hour)
    return out


# ---------------------------------------------------------------------------
# Join guards
# ---------------------------------------------------------------------------
def assert_unique_keys(
    df: pd.DataFrame,
    key_cols: Tuple[str, ...],
    label: str,
) -> None:
    """Raise :class:`ValueError` if ``df`` is not unique on ``key_cols``.

    This guard runs *before* a merge so a duplicated right-hand key can never
    silently multiply rows (the precondition for ``validate='many_to_one'``).
    """
    missing = [col for col in key_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing join-key columns: {missing}")
    duplicates = int(df.duplicated(subset=list(key_cols)).sum())
    if duplicates:
        raise ValueError(
            f"{label} is not unique on {tuple(key_cols)}: "
            f"{duplicates} duplicate key(s) found."
        )


# ---------------------------------------------------------------------------
# Integration steps
# ---------------------------------------------------------------------------
def integrate_traffic_weather(
    traffic: pd.DataFrame,
    weather: pd.DataFrame,
    how: str = "left",
) -> Tuple[pd.DataFrame, dict]:
    """Attach hourly weather observations to each 30-minute traffic window.

    The join key is ``weather_station_id = station_id`` + ``date`` + the hourly
    window. ``how='left'`` keeps every traffic row (unmatched rows are flagged,
    never dropped). The merge is validated many-to-one.
    """
    t = add_weather_hour(traffic)
    wx = weather.rename(columns={"time": WEATHER_HOUR_COL})
    assert_unique_keys(wx, ("station_id", "date", WEATHER_HOUR_COL), "Weather observations")

    merged = t.merge(
        wx,
        left_on=["weather_station_id", "date", WEATHER_HOUR_COL],
        right_on=["station_id", "date", WEATHER_HOUR_COL],
        how=how,
        validate="many_to_one",
        indicator="_merge_weather",
    )

    matched_mask = merged["_merge_weather"].eq("both")
    stats: dict = {
        "join_keys": [
            "weather_station_id = station_id",
            "date = date",
            f"{WEATHER_HOUR_COL} = time (floored to hour)",
        ],
        "join_type": f"{how} (validate='many_to_one')",
        "rows_before": int(len(t)),
        "rows_after": int(len(merged)),
        "matched_rows": int(matched_mask.sum()),
        "unmatched_rows": int((~matched_mask).sum()),
    }

    merged["qc_weather_matched"] = matched_mask.astype(int)
    merged = merged.drop(columns="_merge_weather")
    return merged, stats


def integrate_calendar(
    df: pd.DataFrame,
    calendar: pd.DataFrame,
    flag_defaults: Optional[Dict[str, int]] = None,
    how: str = "left",
) -> Tuple[pd.DataFrame, dict]:
    """Attach calendar events to the integrated frame by standardised ``date``.

    A left merge preserves every traffic row. Calendar flags default to ``0``
    (no event) only where the date has no calendar row - an absence verified to
    mean "no event". ``holiday_name`` / ``event_name`` stay null (structural).
    """
    if flag_defaults is None:
        flag_defaults = CALENDAR_FLAG_DEFAULTS
    cal = calendar.copy()
    assert_unique_keys(cal, CALENDAR_KEY, "Calendar events")

    merged = df.merge(
        cal,
        on="date",
        how=how,
        validate="many_to_one",
        indicator="_merge_calendar",
    )

    matched_mask = merged["_merge_calendar"].eq("both")

    # Default calendar flags only where confirmed absence means "no event".
    defaults_applied: Dict[str, dict] = {}
    for col, default in flag_defaults.items():
        if col in merged.columns:
            filled = int(merged[col].isna().sum())
            merged[col] = merged[col].fillna(default).astype(int)
            defaults_applied[col] = {"default": int(default), "cells_filled": filled}

    stats: dict = {
        "join_keys": ["date = date"],
        "join_type": f"{how} (validate='many_to_one')",
        "rows_before": int(len(df)),
        "rows_after": int(len(merged)),
        "matched_rows": int(matched_mask.sum()),
        "unmatched_rows": int((~matched_mask).sum()),
        "flag_defaults_applied": defaults_applied,
        "name_columns_left_null": [c for c in CALENDAR_NAME_COLS if c in merged.columns],
    }

    merged["qc_calendar_matched"] = matched_mask.astype(int)
    merged = merged.drop(columns="_merge_calendar")
    return merged, stats


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def investigate_unmatched(integrated: pd.DataFrame, limit: int = 20) -> dict:
    """Summarise the distinct join keys that failed to match.

    Returns the count and a small sample of unmatched weather keys and calendar
    dates so they can be investigated rather than silently dropped.
    """
    report: dict = {}

    if {"weather_station_id", "date", WEATHER_HOUR_COL, "qc_weather_matched"}.issubset(
        integrated.columns
    ):
        miss = integrated.loc[
            integrated["qc_weather_matched"] == 0,
            ["weather_station_id", "date", WEATHER_HOUR_COL],
        ].drop_duplicates()
        report["unmatched_weather_keys"] = int(len(miss))
        report["unmatched_weather_keys_sample"] = [
            [str(v) for v in row] for row in miss.head(limit).to_numpy()
        ]

    if {"date", "qc_calendar_matched"}.issubset(integrated.columns):
        miss = integrated.loc[
            integrated["qc_calendar_matched"] == 0, ["date"]
        ].drop_duplicates()
        report["unmatched_calendar_dates"] = int(len(miss))
        report["unmatched_calendar_dates_sample"] = [
            str(v) for v in miss["date"].head(limit)
        ]

    return report


def validate_integration(
    traffic: pd.DataFrame,
    weather: pd.DataFrame,
    calendar: pd.DataFrame,
    integrated: pd.DataFrame,
) -> dict:
    """Build the full join-validation report for the integrated dataset.

    Covers input/output row counts, matching and unmatched records, duplicate
    join keys, row multiplication and missing values after integration.
    """
    validation: dict = {
        "input_rows": {
            "traffic": int(len(traffic)),
            "weather": int(len(weather)),
            "calendar": int(len(calendar)),
        },
        "output_rows": int(len(integrated)),
        "traffic_rows_preserved": bool(len(integrated) == len(traffic)),
        "row_multiplication": int(len(integrated) - len(traffic)),
    }

    # Duplicate join keys in the inputs.
    validation["duplicate_input_keys"] = {
        "traffic": (
            int(traffic.duplicated(subset=list(TRAFFIC_ROW_KEY)).sum())
            if set(TRAFFIC_ROW_KEY).issubset(traffic.columns)
            else None
        ),
        "weather": (
            int(weather.duplicated(subset=list(WEATHER_KEY)).sum())
            if set(WEATHER_KEY).issubset(weather.columns)
            else None
        ),
        "calendar": int(calendar.duplicated(subset=list(CALENDAR_KEY)).sum()),
    }
    # Duplicate traffic keys in the output (fan-out detector).
    present_key = [c for c in TRAFFIC_ROW_KEY if c in integrated.columns]
    validation["duplicate_output_traffic_keys"] = (
        int(integrated.duplicated(subset=present_key).sum()) if present_key else None
    )

    # Match statistics.
    if "qc_weather_matched" in integrated.columns:
        matched = int(integrated["qc_weather_matched"].sum())
        validation["weather_matched_rows"] = matched
        validation["weather_unmatched_rows"] = int(len(integrated) - matched)
    if "qc_calendar_matched" in integrated.columns:
        matched = int(integrated["qc_calendar_matched"].sum())
        validation["calendar_matched_rows"] = matched
        validation["calendar_unmatched_rows"] = int(len(integrated) - matched)

    # Missing values after integration.
    missing = integrated.isna().sum()
    validation["missing_values_after_integration"] = {
        "total": int(missing.sum()),
        "columns": {c: int(n) for c, n in missing.items() if n > 0},
    }

    # Unmatched-record investigation.
    validation["unmatched_investigation"] = investigate_unmatched(integrated)
    return validation


def validate_output_columns(integrated: pd.DataFrame) -> List[str]:
    """Return required integrated columns that are absent (empty = OK)."""
    required = (
        "road_id",
        "date",
        "time",
        WEATHER_HOUR_COL,
        "traffic_volume",
        "weather_condition",
        "temperature",
        "public_holiday",
        "event_flag",
        "roadwork_flag",
        "qc_weather_matched",
        "qc_calendar_matched",
    )
    return [col for col in required if col not in integrated.columns]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_integrated(
    df: pd.DataFrame,
    processed_dir: Path | str = PROCESSED_DIR,
    filename: str = OUTPUT_FILENAME,
) -> Path:
    """Write the integrated dataset to ``data/processed`` and return its path."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / filename
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def integrate_all(
    interim_dir: Path | str = INTERIM_DIR,
) -> Tuple[pd.DataFrame, dict]:
    """Load, integrate and validate the three cleaned datasets.

    Returns:
        ``(integrated, stats)`` where ``integrated`` is the merged DataFrame and
        ``stats`` holds the integration and validation statistics.
    """
    frames = load_cleaned(interim_dir)
    keys = standardize_join_keys(frames["traffic"], frames["weather"], frames["calendar"])
    traffic, weather, calendar = keys["traffic"], keys["weather"], keys["calendar"]

    traffic_weather, weather_stats = integrate_traffic_weather(traffic, weather)
    integrated, calendar_stats = integrate_calendar(traffic_weather, calendar)

    validation = validate_integration(traffic, weather, calendar, integrated)

    stats: dict = {
        "input_rows": validation["input_rows"],
        "output_rows": validation["output_rows"],
        "output_columns": list(integrated.columns),
        "missing_required_columns": validate_output_columns(integrated),
        "traffic_weather": weather_stats,
        "calendar": calendar_stats,
        "validation": validation,
    }
    return integrated, stats


def main() -> None:
    """Run the integration, write the output and print a validation summary."""
    integrated, stats = integrate_all()
    path = save_integrated(integrated)

    print(f"wrote {path}")
    print(f"rows={len(integrated):,}  cols={integrated.shape[1]}")
    print(
        "input rows: "
        f"traffic={stats['input_rows']['traffic']:,}  "
        f"weather={stats['input_rows']['weather']:,}  "
        f"calendar={stats['input_rows']['calendar']:,}"
    )
    validation = stats["validation"]
    print(
        f"weather matched={validation['weather_matched_rows']:,}  "
        f"unmatched={validation['weather_unmatched_rows']:,}"
    )
    print(
        f"calendar matched={validation['calendar_matched_rows']:,}  "
        f"unmatched={validation['calendar_unmatched_rows']:,}"
    )
    print(f"row multiplication: {validation['row_multiplication']}")
    print(
        f"duplicate output traffic keys: "
        f"{validation['duplicate_output_traffic_keys']}"
    )
    print()
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
