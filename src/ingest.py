"""FlowCast - Phase 2: source dataset ingestion and validation.

This module loads the three original FlowCast source tables (traffic sensor
logs, weather observations, calendar events) from ``data/raw`` and produces
read-only validation summaries.

Design rules enforced here:

* Raw CSVs are opened **read-only** and are never written to or modified.
* No cleaning, type coercion, merging or feature engineering is performed.
* Missing files raise :class:`FileNotFoundError` with an actionable message.

Typical use::

    from src.ingest import load_all, summarize_all

    frames = load_all()          # {dataset_name: DataFrame}
    summaries = summarize_all()  # {dataset_name: summary dict}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"


# ---------------------------------------------------------------------------
# Dataset specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """Static description of a source dataset.

    Attributes:
        name: Logical dataset name used throughout the project.
        filename: File name inside the raw data directory.
        required_columns: Columns the dataset must provide.
        expected_rows: Expected row count (``None`` disables the check).
        expected_columns: Expected column count (``None`` disables the check).
        date_column: Name of the date column used for range reporting.
        date_format: ``strptime`` format used to parse the date column.
        key_columns: Natural key used for duplicate-key reporting.
        categorical_columns: Low-cardinality columns to profile.
    """

    name: str
    filename: str
    required_columns: Tuple[str, ...]
    expected_rows: Optional[int] = None
    expected_columns: Optional[int] = None
    date_column: str = "date"
    date_format: Optional[str] = None
    key_columns: Tuple[str, ...] = ()
    categorical_columns: Tuple[str, ...] = ()


TRAFFIC_SPEC = DatasetSpec(
    name="traffic_sensor_log",
    filename="traffic_sensor_log.csv",
    required_columns=(
        "road_id",
        "road_name",
        "latitude",
        "longitude",
        "weather_station_id",
        "date",
        "time",
        "traffic_volume",
        "vehicle_count",
        "vehicle_type_dist",
        "avg_speed",
        "occupancy",
        "congestion_level",
        "travel_time",
        "accident_count",
        "signal_timing",
        "road_capacity",
    ),
    expected_rows=178_468,
    expected_columns=17,
    date_column="date",
    date_format="%Y-%m-%d",
    key_columns=("road_id", "date", "time"),
    categorical_columns=(
        "road_id",
        "road_name",
        "weather_station_id",
        "congestion_level",
        "signal_timing",
    ),
)

WEATHER_SPEC = DatasetSpec(
    name="weather_observations",
    filename="weather_observations.csv",
    required_columns=(
        "station_id",
        "date",
        "time",
        "weather_condition",
        "temperature",
        "rainfall",
        "visibility",
    ),
    expected_rows=10_872,
    expected_columns=7,
    date_column="date",
    date_format="%d/%m/%Y",  # weather dates are day-first
    key_columns=("station_id", "date", "time"),
    categorical_columns=("station_id", "weather_condition"),
)

CALENDAR_SPEC = DatasetSpec(
    name="calendar_events",
    filename="calendar_events.csv",
    required_columns=(
        "date",
        "public_holiday",
        "holiday_name",
        "event_flag",
        "event_name",
        "roadwork_flag",
    ),
    expected_rows=151,
    expected_columns=6,
    date_column="date",
    date_format="%Y-%m-%d",
    key_columns=("date",),
    categorical_columns=("holiday_name", "event_name"),
)

DATASET_SPECS: Dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (TRAFFIC_SPEC, WEATHER_SPEC, CALENDAR_SPEC)
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def get_spec(name: str) -> DatasetSpec:
    """Return the :class:`DatasetSpec` for ``name``.

    Raises:
        KeyError: If ``name`` is not a known dataset.
    """
    try:
        return DATASET_SPECS[name]
    except KeyError as exc:
        known = ", ".join(sorted(DATASET_SPECS))
        raise KeyError(f"Unknown dataset '{name}'. Known datasets: {known}") from exc


def dataset_path(name: str, raw_dir: Path | str = DEFAULT_RAW_DIR) -> Path:
    """Return the absolute path of a source dataset without reading it."""
    spec = get_spec(name)
    return Path(raw_dir) / spec.filename


def load_dataset(name: str, raw_dir: Path | str = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load a single source dataset as a :class:`pandas.DataFrame`.

    The CSV is read read-only; the file on disk is never modified.

    Args:
        name: Logical dataset name (see :data:`DATASET_SPECS`).
        raw_dir: Directory holding the raw CSV files.

    Returns:
        The loaded DataFrame.

    Raises:
        KeyError: ``name`` is not a known dataset.
        FileNotFoundError: The CSV does not exist in ``raw_dir``.
    """
    spec = get_spec(name)
    path = dataset_path(name, raw_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset '{name}' not found. Expected file: {path}. "
            f"Copy the source CSV into '{Path(raw_dir)}' before ingesting."
        )
    # low_memory=False keeps column dtypes stable across the whole file.
    return pd.read_csv(path, low_memory=False)


def load_all(raw_dir: Path | str = DEFAULT_RAW_DIR) -> Dict[str, pd.DataFrame]:
    """Load every source dataset.

    Args:
        raw_dir: Directory holding the raw CSV files.

    Returns:
        Mapping of dataset name to DataFrame.

    Raises:
        FileNotFoundError: If any expected CSV is missing.
    """
    return {name: load_dataset(name, raw_dir) for name in DATASET_SPECS}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def validate_required_columns(
    df: pd.DataFrame, spec: DatasetSpec
) -> List[str]:
    """Return the required columns that are absent from ``df``.

    An empty list means the frame satisfies the column contract.
    """
    return [col for col in spec.required_columns if col not in df.columns]


def find_missing_columns(name: str, raw_dir: Path | str = DEFAULT_RAW_DIR) -> List[str]:
    """Convenience wrapper: load ``name`` and report missing required columns."""
    spec = get_spec(name)
    return validate_required_columns(load_dataset(name, raw_dir), spec)


def _parse_dates(series: pd.Series, date_format: Optional[str]) -> pd.Series:
    """Parse a date column for range reporting only (never mutates the frame)."""
    return pd.to_datetime(series, format=date_format, errors="coerce")


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summarize_dataset(df: pd.DataFrame, spec: DatasetSpec) -> dict:
    """Build a read-only validation summary for a single dataset.

    Args:
        df: The loaded DataFrame.
        spec: The dataset specification.

    Returns:
        A dictionary describing shape, dtypes, missing values, duplicates,
        date range and categorical cardinality.
    """
    missing_per_column = df.isna().sum()

    summary: dict = {
        "name": spec.name,
        "filename": spec.filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_total": int(missing_per_column.sum()),
        "missing_per_column": {
            col: int(cnt)
            for col, cnt in missing_per_column.items()
            if cnt > 0
        },
        "missing_columns": sorted(
            col for col, cnt in missing_per_column.items() if cnt > 0
        ),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_key_rows": (
            int(df.duplicated(subset=list(spec.key_columns)).sum())
            if spec.key_columns
            else None
        ),
        "key_columns": list(spec.key_columns),
        "missing_required_columns": validate_required_columns(df, spec),
        "expected_rows": spec.expected_rows,
        "expected_columns": spec.expected_columns,
        "dimensions_match": (
            (spec.expected_rows is None or df.shape[0] == spec.expected_rows)
            and (spec.expected_columns is None or df.shape[1] == spec.expected_columns)
        ),
    }

    # Date range (parsed only for reporting; the frame is left untouched).
    if spec.date_column in df.columns:
        parsed = _parse_dates(df[spec.date_column], spec.date_format)
        unparsed = int(parsed.isna().sum() - df[spec.date_column].isna().sum())
        summary["date_column"] = spec.date_column
        summary["date_min"] = (
            parsed.min().strftime("%Y-%m-%d") if parsed.notna().any() else None
        )
        summary["date_max"] = (
            parsed.max().strftime("%Y-%m-%d") if parsed.notna().any() else None
        )
        summary["unparsed_dates"] = max(unparsed, 0)

    # Categorical cardinality.
    summary["categorical"] = {}
    for col in spec.categorical_columns:
        if col in df.columns:
            vc = df[col].value_counts(dropna=False)
            summary["categorical"][col] = {
                "n_unique": int(df[col].nunique(dropna=True)),
                "top_values": {str(k): int(v) for k, v in vc.head(10).items()},
            }

    return summary


def summarize_all(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Dict[str, dict]:
    """Load and summarise every source dataset."""
    return {
        name: summarize_dataset(df, get_spec(name))
        for name, df in load_all(raw_dir).items()
    }


def format_summary(summary: dict) -> str:
    """Render a single dataset summary as human-readable text."""
    lines: List[str] = []
    lines.append(f"=== {summary['name']} ({summary['filename']}) ===")
    lines.append(f"Shape            : {summary['rows']:,} rows x {summary['columns']} cols")
    lines.append(
        f"Expected         : {summary['expected_rows']:,} rows x "
        f"{summary['expected_columns']} cols -> match={summary['dimensions_match']}"
    )
    lines.append(f"Missing columns  : {summary['missing_required_columns'] or 'none'}")
    lines.append(f"Missing cells    : {summary['missing_total']:,}")
    if summary["missing_per_column"]:
        for col, cnt in summary["missing_per_column"].items():
            lines.append(f"    - {col}: {cnt:,}")
    lines.append(f"Duplicate rows   : {summary['duplicate_rows']:,}")
    if summary["duplicate_key_rows"] is not None:
        lines.append(
            f"Duplicate keys   : {summary['duplicate_key_rows']:,} "
            f"on {summary['key_columns']}"
        )
    lines.append(
        f"Date range       : {summary.get('date_min')} -> {summary.get('date_max')}"
    )
    for col, info in summary.get("categorical", {}).items():
        lines.append(f"Categorical [{col}] : {info['n_unique']} unique")
    return "\n".join(lines)


def main() -> None:
    """Print validation summaries for all datasets (read-only)."""
    for summary in summarize_all().values():
        print(format_summary(summary))
        print()


if __name__ == "__main__":
    main()
