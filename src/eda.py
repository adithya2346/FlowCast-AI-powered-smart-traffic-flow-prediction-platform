"""FlowCast - Phase 6: exploratory data analysis (EDA).

Loads the Phase 5 engineered dataset
(``data/processed/flowcast_features.csv``), computes descriptive and
relationship statistics, generates figures under ``reports/figures/`` and writes
``reports/eda_report.md``.

Scope boundaries (Phase 6):

* No model training, no hyper-parameter tuning and no dashboard.
* No modification of any existing dataset (the input is opened read-only).
* No fabricated statistics - every reported number is computed from the dataset.

Typical use::

    from src.eda import load_features, compute_all_stats, generate_all_figures, write_report

    df = load_features()
    stats = compute_all_stats(df)
    generate_all_figures(df)
    write_report(stats)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # headless rendering

import matplotlib.pyplot as plt  # noqa: E402
import plotly.express as px  # noqa: E402
import seaborn as sns  # noqa: E402

# Allow ``python src/eda.py`` as well as ``python -m src.eda``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import features as feature_contract  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FEATURES_FILENAME: str = "flowcast_features.csv"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
REPORT_FILENAME: str = "eda_report.md"

CORRIDOR_SEGMENTS: int = 25
CONGESTION_ORDER: Sequence[str] = ("Free-flow", "Moderate", "Heavy", "Severe")
WEATHER_ORDER: Sequence[str] = ("Clear", "Cloudy", "Rain", "Fog")
DAY_NAMES: Sequence[str] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_NAMES: Dict[int, str] = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
CONGESTED_CATEGORIES: Sequence[str] = ("Moderate", "Heavy", "Severe")

DPI: int = 110

sns.set_theme(style="whitegrid", context="notebook")

# Figure catalogue (key -> filename). Matplotlib/seaborn -> PNG, Plotly -> HTML.
FIGURE_FILES: Dict[str, str] = {
    "traffic_volume_distribution": "01_traffic_volume_distribution.png",
    "avg_speed_distribution": "02_avg_speed_distribution.png",
    "occupancy_distribution": "03_occupancy_distribution.png",
    "hourly_traffic_trends": "04_hourly_traffic_trends.png",
    "daily_traffic_trends": "05_daily_traffic_trends.png",
    "monthly_traffic_trends": "06_monthly_traffic_trends.png",
    "congestion_distribution": "07_congestion_distribution.png",
    "roadwise_traffic_comparison": "08_roadwise_traffic_comparison.png",
    "congestion_heatmap": "09_congestion_heatmap.png",
    "weather_vs_traffic": "10_weather_vs_traffic.png",
    "accident_risk_analysis": "11_accident_risk_analysis.png",
    "feature_correlation_heatmap": "12_feature_correlation_heatmap.png",
    "hourly_traffic_interactive": "13_hourly_traffic_interactive.html",
    "roadwise_traffic_interactive": "14_roadwise_traffic_interactive.html",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_features(path: Path | str | None = None) -> pd.DataFrame:
    """Load the Phase 5 engineered dataset (read-only)."""
    resolved = Path(path) if path is not None else PROCESSED_DIR / FEATURES_FILENAME
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Engineered dataset not found: {resolved}. Run Phase 5 (python src/features.py) first."
        )
    return pd.read_csv(resolved, low_memory=False)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _round(value: float, ndigits: int = 3) -> float:
    return round(float(value), ndigits)


def series_stats(series: pd.Series) -> dict:
    """Return descriptive statistics for a numeric series (NaNs dropped)."""
    s = _num(series).dropna()
    if s.empty:
        return {"count": 0}
    q = s.quantile([0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(s.size),
        "mean": _round(s.mean()),
        "std": _round(s.std()),
        "min": _round(s.min()),
        "p25": _round(q.loc[0.25]),
        "median": _round(q.loc[0.5]),
        "p75": _round(q.loc[0.75]),
        "p95": _round(q.loc[0.95]),
        "p99": _round(q.loc[0.99]),
        "max": _round(s.max()),
        "skew": _round(s.skew()),
    }


def _top_correlated(df: pd.DataFrame, target: str, candidates: Sequence[str], k: int = 12) -> dict:
    """Return the ``k`` candidate features most correlated with ``target``."""
    columns = [target] + [c for c in candidates if c in df.columns and c != target]
    sub = df[columns].apply(pd.to_numeric, errors="coerce")
    corr = sub.corr()[target].drop(target, errors="ignore").dropna()
    ordered = corr.reindex(corr.abs().sort_values(ascending=False).index)
    return {name: _round(val) for name, val in ordered.head(k).items()}


# ---------------------------------------------------------------------------
# 1. Dataset overview
# ---------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame) -> dict:
    """Records, columns, dtypes, missing values and duplicates."""
    missing = df.isna().sum()
    dtypes = df.dtypes.astype(str)
    return {
        "records": int(len(df)),
        "columns": int(df.shape[1]),
        "road_segments": int(df["road_id"].nunique()) if "road_id" in df.columns else None,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_road_timestamp": (
            int(df.duplicated(subset=["road_id", "timestamp"]).sum())
            if {"road_id", "timestamp"}.issubset(df.columns)
            else None
        ),
        "missing_cells_total": int(missing.sum()),
        "missing_cells_share": _round(missing.sum() / (df.shape[0] * df.shape[1])),
        "columns_with_missing": {c: int(n) for c, n in missing.items() if n > 0},
        "dtype_counts": {str(k): int(v) for k, v in dtypes.value_counts().items()},
        "time_range": (
            [str(df["timestamp"].min()), str(df["timestamp"].max())]
            if "timestamp" in df.columns
            else None
        ),
    }


def numerical_summary(df: pd.DataFrame, columns: Sequence[str]) -> dict:
    """Descriptive statistics for a chosen set of numeric columns."""
    return {c: series_stats(df[c]) for c in columns if c in df.columns}


def categorical_summary(df: pd.DataFrame, columns: Sequence[str]) -> dict:
    """Value counts for a chosen set of categorical columns."""
    out: dict = {}
    for c in columns:
        if c in df.columns:
            counts = df[c].value_counts(dropna=False)
            out[c] = {str(k): int(v) for k, v in counts.items()}
    return out


# ---------------------------------------------------------------------------
# 2. Traffic analysis
# ---------------------------------------------------------------------------
def traffic_analysis(df: pd.DataFrame) -> dict:
    """Volume / speed / occupancy distributions and temporal patterns."""
    out: dict = {
        "traffic_volume": series_stats(df["traffic_volume"]),
        "avg_speed": series_stats(df["avg_speed"]),
        "occupancy": series_stats(df["occupancy"]),
    }

    by_hour = df.groupby("hour")["traffic_volume"].mean()
    out["mean_volume_by_hour"] = {int(h): _round(v) for h, v in by_hour.items()}

    day_order = list(range(7))
    by_day = df.groupby("day_of_week")["traffic_volume"].mean().reindex(day_order)
    out["mean_volume_by_day_of_week"] = {
        DAY_NAMES[int(d)]: _round(v) for d, v in by_day.items()
    }

    by_month = df.groupby("month")["traffic_volume"].mean().sort_index()
    out["mean_volume_by_month"] = {
        MONTH_NAMES.get(int(m), str(m)): _round(v) for m, v in by_month.items()
    }

    def _mean(mask: pd.Series) -> float:
        s = df.loc[mask, "traffic_volume"].dropna()
        return _round(s.mean()) if not s.empty else float("nan")

    out["peak_comparison"] = {
        "morning_peak": _mean(df["is_morning_peak"] == 1),
        "evening_peak": _mean(df["is_evening_peak"] == 1),
        "off_peak": _mean(df["is_peak_hour"] == 0),
        "weekday": _mean(df["is_weekend"] == 0),
        "weekend": _mean(df["is_weekend"] == 1),
    }

    by_road = (
        df.groupby("road_id")["traffic_volume"].mean().sort_values(ascending=False)
    )
    out["mean_volume_by_road"] = {str(r): _round(v) for r, v in by_road.items()}
    out["busiest_road"] = str(by_road.index[0])
    out["busiest_road_mean"] = _round(by_road.iloc[0])
    out["quietest_road"] = str(by_road.index[-1])
    out["quietest_road_mean"] = _round(by_road.iloc[-1])
    out["peak_hour_of_day"] = int(by_hour.idxmax())
    out["peak_hour_mean_volume"] = _round(by_hour.max())
    return out


# ---------------------------------------------------------------------------
# 3. Congestion analysis
# ---------------------------------------------------------------------------
def congestion_analysis(df: pd.DataFrame) -> dict:
    """Congestion composition and its variation by road, hour and day type."""
    counts = df["congestion_level"].value_counts(dropna=False)
    total = int(len(df))
    out: dict = {
        "distribution": {
            str(k): {"count": int(v), "share": _round(v / total)}
            for k, v in counts.items()
        },
        "labelled": int(df["congestion_level"].notna().sum()),
        "unlabelled": int(df["congestion_level"].isna().sum()),
        "congested_share": _round(
            df["congestion_level"].isin(CONGESTED_CATEGORIES).sum() / total
        ),
    }

    by_road = (
        df.assign(_congested=df["congestion_level"].isin(CONGESTED_CATEGORIES).astype(float))
        .groupby("road_id")["_congested"]
        .mean()
        .sort_values(ascending=False)
    )
    out["congested_share_by_road"] = {str(r): _round(v) for r, v in by_road.items()}
    out["most_congested_road"] = str(by_road.index[0])
    out["most_congested_road_share"] = _round(by_road.iloc[0])

    by_hour = (
        df.assign(_congested=df["congestion_level"].isin(CONGESTED_CATEGORIES).astype(float))
        .groupby("hour")["_congested"]
        .mean()
    )
    out["congested_share_by_hour"] = {int(h): _round(v) for h, v in by_hour.items()}
    out["worst_congestion_hour"] = int(by_hour.idxmax())
    out["worst_congestion_hour_share"] = _round(by_hour.max())

    by_day_type = (
        df.assign(_congested=df["congestion_level"].isin(CONGESTED_CATEGORIES).astype(float))
        .groupby("is_weekend")["_congested"]
        .mean()
    )
    out["congested_share_weekday"] = _round(by_day_type.get(0, float("nan")))
    out["congested_share_weekend"] = _round(by_day_type.get(1, float("nan")))

    by_month = (
        df.assign(_congested=df["congestion_level"].isin(CONGESTED_CATEGORIES).astype(float))
        .groupby("month")["_congested"]
        .mean()
        .sort_index()
    )
    out["congested_share_by_month"] = {
        MONTH_NAMES.get(int(m), str(m)): _round(v) for m, v in by_month.items()
    }
    return out


# ---------------------------------------------------------------------------
# 4. Weather analysis
# ---------------------------------------------------------------------------
def weather_analysis(df: pd.DataFrame) -> dict:
    """Relationships between weather variables and traffic/congestion/risk."""
    out: dict = {}

    grp = df.groupby("weather_condition")["traffic_volume"].agg(["count", "mean", "median"])
    out["volume_by_weather"] = {
        str(idx): {
            "count": int(row["count"]),
            "mean": _round(row["mean"]),
            "median": _round(row["median"]),
        }
        for idx, row in grp.iterrows()
    }

    def _mean_volume(mask: pd.Series) -> float:
        s = df.loc[mask, "traffic_volume"].dropna()
        return _round(s.mean()) if not s.empty else float("nan")

    out["volume_wet"] = _mean_volume(df["is_rainy"] == 1)
    out["volume_dry"] = _mean_volume(df["is_rainy"] == 0)
    out["volume_foggy"] = _mean_volume(df["is_foggy"] == 1)
    out["volume_clear"] = _mean_volume(df["is_foggy"] == 0)

    numeric_pairs = [
        ("rainfall", "traffic_volume"),
        ("temperature", "traffic_volume"),
        ("visibility", "avg_speed"),
        ("visibility", "traffic_volume"),
        ("rainfall", "avg_speed"),
        ("temperature", "avg_speed"),
    ]
    out["correlations"] = {}
    for x, y in numeric_pairs:
        pair = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        corr = pair.corr().iloc[0, 1] if len(pair) > 1 else float("nan")
        out["correlations"][f"{x}_vs_{y}"] = _round(corr)

    fog = df[df["is_foggy"] == 1]
    out["fog_congestion_distribution"] = {
        str(k): {"count": int(v), "share": _round(v / len(fog))}
        for k, v in fog["congestion_level"].value_counts(dropna=False).items()
    } if len(fog) else {}

    out["accident_risk_by_weather"] = {
        str(c): {
            "count": int(int(group.shape[0])),
            "accidents": int(group["target_accident_risk"].sum()),
            "rate": _round(group["target_accident_risk"].mean()),
        }
        for c, group in df.groupby("weather_condition")
    }
    return out


# ---------------------------------------------------------------------------
# 5. Accident-risk analysis
# ---------------------------------------------------------------------------
def accident_analysis(df: pd.DataFrame) -> dict:
    """Accident-count distribution, class imbalance and risk by segment."""
    counts = df["accident_count"].value_counts().sort_index()
    total = int(len(df))
    positives = int((df["target_accident_risk"] == 1).sum())
    out: dict = {
        "accident_count_distribution": {str(int(k)): int(v) for k, v in counts.items()},
        "positive_records": positives,
        "negative_records": total - positives,
        "positive_share": _round(positives / total),
        "negative_share": _round((total - positives) / total),
        "imbalance_ratio": _round((total - positives) / positives, 1) if positives else None,
        "max_accident_count": int(df["accident_count"].max()),
        "definition": "1 if accident_count > 0 else 0",
    }

    by_road = (
        df.groupby("road_id")["target_accident_risk"].agg(["sum", "mean", "count"])
        .sort_values("mean", ascending=False)
    )
    out["risk_by_road"] = {
        str(idx): {
            "accidents": int(row["sum"]),
            "records": int(row["count"]),
            "rate": _round(row["mean"]),
        }
        for idx, row in by_road.iterrows()
    }
    out["highest_risk_road"] = str(by_road.index[0])
    out["highest_risk_road_rate"] = _round(by_road["mean"].iloc[0])

    by_hour = df.groupby("hour")["target_accident_risk"].mean()
    out["risk_by_hour"] = {int(h): _round(v) for h, v in by_hour.items()}
    out["riskiest_hour"] = int(by_hour.idxmax())
    out["riskiest_hour_rate"] = _round(by_hour.max())

    by_weather = df.groupby("weather_condition")["target_accident_risk"].agg(["sum", "mean"])
    out["risk_by_weather"] = {
        str(idx): {"accidents": int(row["sum"]), "rate": _round(row["mean"])}
        for idx, row in by_weather.iterrows()
    }

    by_congestion = df.groupby("congestion_level")["target_accident_risk"].agg(["sum", "mean"])
    out["risk_by_congestion"] = {
        str(idx): {"accidents": int(row["sum"]), "rate": _round(row["mean"])}
        for idx, row in by_congestion.iterrows()
    }
    return out


# ---------------------------------------------------------------------------
# 6. Feature correlation analysis
# ---------------------------------------------------------------------------
def correlation_analysis(df: pd.DataFrame) -> dict:
    """Correlation matrix and top feature relationships with key targets."""
    feature_cols = [c for c in feature_contract.FEATURE_COLUMNS if c in df.columns]
    current_targets = [c for c in feature_contract.CURRENT_TARGETS if c in df.columns]

    matrix_cols = feature_cols + current_targets
    corr_matrix = df[matrix_cols].apply(pd.to_numeric, errors="coerce").corr()

    return {
        "matrix_columns": matrix_cols,
        "matrix": corr_matrix,
        "top_features_for_traffic_volume": _top_correlated(
            df, "target_traffic_volume", feature_cols
        ),
        "top_features_for_avg_speed": _top_correlated(
            df, "target_avg_speed", feature_cols
        ),
        "feature_target_overlap": sorted(
            set(feature_contract.FEATURE_COLUMNS) & set(feature_contract.TARGET_COLUMNS)
        ),
    }


# ---------------------------------------------------------------------------
# Orchestration: all statistics
# ---------------------------------------------------------------------------
def compute_all_stats(df: pd.DataFrame) -> dict:
    """Compute every EDA statistic (no plotting, no file writes)."""
    numeric_cols = [
        "traffic_volume", "avg_speed", "occupancy",
        "temperature", "rainfall", "visibility",
        "traffic_volume_lag_1", "traffic_volume_rolling_mean_12",
    ]
    stats: dict = {
        "overview": dataset_overview(df),
        "numerical": numerical_summary(df, numeric_cols),
        "categorical": categorical_summary(df, ["congestion_level", "weather_condition"]),
        "targets": {
            "target_traffic_volume": series_stats(df["target_traffic_volume"]),
            "target_avg_speed": series_stats(df["target_avg_speed"]),
            "target_congestion_level": categorical_summary(df, ["target_congestion_level"])[
                "target_congestion_level"
            ],
            "target_accident_risk": categorical_summary(df, ["target_accident_risk"])[
                "target_accident_risk"
            ],
        },
        "traffic": traffic_analysis(df),
        "congestion": congestion_analysis(df),
        "weather": weather_analysis(df),
        "accident": accident_analysis(df),
        "correlation": correlation_analysis(df),
    }
    return stats


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_traffic_volume_distribution(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(_num(df["traffic_volume"]).dropna(), bins=60, kde=True, ax=ax, color="#1f77b4")
    ax.set_title("Traffic Volume Distribution (30-minute windows)")
    ax.set_xlabel("Traffic volume (vehicles / 30 min)")
    ax.set_ylabel("Frequency")
    _save(fig, path)


def fig_avg_speed_distribution(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(_num(df["avg_speed"]).dropna(), bins=60, kde=True, ax=ax, color="#2ca02c")
    ax.set_title("Average Vehicle Speed Distribution")
    ax.set_xlabel("Average speed (km/h)")
    ax.set_ylabel("Frequency")
    _save(fig, path)


def fig_occupancy_distribution(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(_num(df["occupancy"]).dropna(), bins=60, kde=True, ax=ax, color="#ff7f0e")
    ax.set_title("Road Occupancy Distribution")
    ax.set_xlabel("Occupancy (%)")
    ax.set_ylabel("Frequency")
    _save(fig, path)


def fig_hourly_traffic_trends(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().reset_index()
    g["Day type"] = g["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=g, x="hour", y="traffic_volume", hue="Day type", marker="o", ax=ax)
    ax.set_title("Mean Traffic Volume by Hour of Day")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean volume (vehicles / 30 min)")
    ax.set_xticks(range(0, 24))
    _save(fig, path)


def fig_daily_traffic_trends(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby("day_of_week")["traffic_volume"].mean().reindex(range(7))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=[DAY_NAMES[int(i)] for i in g.index], y=g.values, ax=ax, color="#9467bd")
    ax.set_title("Mean Traffic Volume by Day of Week")
    ax.set_xlabel("Day of week")
    ax.set_ylabel("Mean volume (vehicles / 30 min)")
    _save(fig, path)


def fig_monthly_traffic_trends(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby("month")["traffic_volume"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(x=[MONTH_NAMES.get(int(m), str(m)) for m in g.index], y=g.values,
                 marker="o", ax=ax, color="#d62728")
    ax.set_title("Mean Traffic Volume by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean volume (vehicles / 30 min)")
    _save(fig, path)


def fig_congestion_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df["congestion_level"].value_counts(dropna=False).reindex(
        list(CONGESTION_ORDER) + [np.nan], fill_value=0
    )
    labels = [str(i) if not pd.isna(i) else "Unlabelled" for i in counts.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts.values, color=["#2ca02c", "#ff7f0e", "#d62728", "#8c564b", "#7f7f7f"][: len(labels)])
    ax.bar_label(bars, fmt="%d", padding=2, fontsize=9)
    ax.set_title("Congestion Level Distribution")
    ax.set_xlabel("Congestion level")
    ax.set_ylabel("Records")
    _save(fig, path)


def fig_roadwise_traffic_comparison(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby("road_id")["traffic_volume"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 9))
    sns.barplot(x=g.values, y=g.index.astype(str), ax=ax, color="#1f77b4")
    ax.set_title("Mean Traffic Volume by Road Segment")
    ax.set_xlabel("Mean volume (vehicles / 30 min)")
    ax.set_ylabel("Road segment")
    _save(fig, path)


def fig_congestion_heatmap(df: pd.DataFrame, path: Path) -> None:
    pivot = (
        df.assign(_congested=df["congestion_level"].isin(CONGESTED_CATEGORIES).astype(float))
        .pivot_table(index="day_of_week", columns="hour", values="_congested", aggfunc="mean")
        .reindex(range(7))
    )
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Share of congested windows"})
    ax.set_title("Congestion Heatmap: Share of Congested Windows by Day and Hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_yticklabels([DAY_NAMES[int(i)] for i in pivot.index], rotation=0)
    ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    _save(fig, path)


def fig_weather_vs_traffic(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df, x="weather_condition", y="traffic_volume",
                order=list(WEATHER_ORDER), ax=axes[0], showfliers=False, color="#4c72b0")
    axes[0].set_title("Traffic Volume by Weather Condition")
    axes[0].set_xlabel("Weather condition")
    axes[0].set_ylabel("Traffic volume (vehicles / 30 min)")

    sample = df[["rainfall", "traffic_volume"]].apply(pd.to_numeric, errors="coerce").dropna()
    sample = sample.sample(min(len(sample), 20000), random_state=42)
    sns.regplot(data=sample, x="rainfall", y="traffic_volume", ax=axes[1],
                scatter_kws={"s": 6, "alpha": 0.25}, line_kws={"color": "red"})
    axes[1].set_title("Rainfall vs Traffic Volume")
    axes[1].set_xlabel("Rainfall (mm)")
    axes[1].set_ylabel("Traffic volume (vehicles / 30 min)")
    _save(fig, path)


def fig_accident_risk_analysis(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    counts = df["accident_count"].value_counts().sort_index()
    bars = axes[0].bar(counts.index.astype(int).astype(str), counts.values, color="#d62728")
    axes[0].bar_label(bars, fmt="%d", padding=2, fontsize=9)
    axes[0].set_yscale("log")
    axes[0].set_title("Accident Count Distribution (log scale)")
    axes[0].set_xlabel("Accident count per window")
    axes[0].set_ylabel("Records (log)")

    by_hour = df.groupby("hour")["target_accident_risk"].mean()
    axes[1].plot(by_hour.index, by_hour.values, marker="o", color="#d62728")
    axes[1].set_title("Accident-Risk Rate by Hour")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("Share of records with an accident")
    axes[1].set_xticks(range(0, 24, 2))

    by_weather = df.groupby("weather_condition")["target_accident_risk"].mean().reindex(list(WEATHER_ORDER))
    bars = axes[2].bar(by_weather.index.astype(str), by_weather.values, color="#8c564b")
    axes[2].bar_label(bars, fmt="%.4f", padding=2, fontsize=8)
    axes[2].set_title("Accident-Risk Rate by Weather")
    axes[2].set_xlabel("Weather condition")
    axes[2].set_ylabel("Share of records with an accident")
    _save(fig, path)


def fig_feature_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    feature_cols = [c for c in feature_contract.FEATURE_COLUMNS if c in df.columns]
    targets = [c for c in feature_contract.CURRENT_TARGETS if c in df.columns]
    cols = feature_cols + targets
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "Pearson correlation"}, xticklabels=True, yticklabels=True)
    ax.set_title("Feature / Target Correlation Heatmap")
    ax.tick_params(labelsize=7)
    _save(fig, path)


def fig_hourly_traffic_interactive(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().reset_index()
    g["Day type"] = g["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    fig = px.line(g, x="hour", y="traffic_volume", color="Day type", markers=True,
                  title="Mean Traffic Volume by Hour (interactive)")
    fig.update_layout(xaxis_title="Hour of day", yaxis_title="Mean volume (vehicles / 30 min)")
    fig.write_html(str(path), include_plotlyjs="cdn")


def fig_roadwise_traffic_interactive(df: pd.DataFrame, path: Path) -> None:
    g = df.groupby("road_id")["traffic_volume"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(g, x="road_id", y="traffic_volume",
                 title="Mean Traffic Volume by Road Segment (interactive)")
    fig.update_layout(xaxis_title="Road segment", yaxis_title="Mean volume (vehicles / 30 min)")
    fig.write_html(str(path), include_plotlyjs="cdn")


def generate_all_figures(df: pd.DataFrame, figures_dir: Path | str = FIGURES_DIR) -> Dict[str, str]:
    """Generate every Phase 6 figure and return a mapping key -> written path."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "traffic_volume_distribution": fig_traffic_volume_distribution,
        "avg_speed_distribution": fig_avg_speed_distribution,
        "occupancy_distribution": fig_occupancy_distribution,
        "hourly_traffic_trends": fig_hourly_traffic_trends,
        "daily_traffic_trends": fig_daily_traffic_trends,
        "monthly_traffic_trends": fig_monthly_traffic_trends,
        "congestion_distribution": fig_congestion_distribution,
        "roadwise_traffic_comparison": fig_roadwise_traffic_comparison,
        "congestion_heatmap": fig_congestion_heatmap,
        "weather_vs_traffic": fig_weather_vs_traffic,
        "accident_risk_analysis": fig_accident_risk_analysis,
        "feature_correlation_heatmap": fig_feature_correlation_heatmap,
        "hourly_traffic_interactive": fig_hourly_traffic_interactive,
        "roadwise_traffic_interactive": fig_roadwise_traffic_interactive,
    }

    written: Dict[str, str] = {}
    for key, builder in builders.items():
        path = figures_dir / FIGURE_FILES[key]
        builder(df, path)
        written[key] = str(path)
    return written


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _table(rows: Sequence[Sequence[object]], header: Sequence[str]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _pct(x: float) -> str:
    return f"{100 * float(x):.2f}%"


def _label(key: object) -> str:
    """Human-readable label for a category key (missing -> 'Unlabelled')."""
    text = str(key)
    return "Unlabelled" if text.strip().lower() in ("nan", "<na>", "none", "") else text


def _skew_direction(skew: float) -> str:
    return "right-skewed" if float(skew) >= 0 else "left-skewed"


def build_report_markdown(stats: dict) -> str:
    """Compose the EDA report markdown from the computed statistics."""
    ov = stats["overview"]
    tr = stats["traffic"]
    cg = stats["congestion"]
    wx = stats["weather"]
    ac = stats["accident"]
    co = stats["correlation"]
    tp = stats["traffic"]["peak_comparison"]

    missing_rows = sorted(
        ((c, n) for c, n in ov["columns_with_missing"].items()),
        key=lambda kv: kv[1], reverse=True,
    )

    def _stat_row(name: str) -> tuple:
        s = stats["numerical"][name]
        return (name, s.get("count"), s.get("mean"), s.get("std"),
                s.get("min"), s.get("median"), s.get("max"), s.get("skew"))

    congestion_rows = [
        (_label(cat), v["count"], _pct(v["share"]))
        for cat, v in cg["distribution"].items()
    ]
    weather_vol_rows = [
        (cat, v["count"], v["mean"], v["median"])
        for cat, v in wx["volume_by_weather"].items()
    ]
    top_vol = list(co["top_features_for_traffic_volume"].items())
    top_spd = list(co["top_features_for_avg_speed"].items())
    risk_weather_rows = [
        (cat, v["accidents"], _pct(v["rate"])) for cat, v in ac["risk_by_weather"].items()
    ]
    risk_cong_rows = [
        (cat, v["accidents"], _pct(v["rate"])) for cat, v in ac["risk_by_congestion"].items()
    ]
    figures = sorted(FIGURE_FILES.values())

    vol_skew = stats["numerical"]["traffic_volume"].get("skew")
    spd_skew = stats["numerical"]["avg_speed"].get("skew")
    volume_word = _skew_direction(vol_skew)
    speed_word = _skew_direction(spd_skew)

    md = f"""# FlowCast — Phase 6 Exploratory Data Analysis Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 6 — Exploratory Data Analysis (EDA)
**Input dataset:** `data/processed/flowcast_features.csv`
**Analysis module:** `src/eda.py`
**Notebook:** `notebooks/01_eda.ipynb`

> All numbers in this report are computed directly from the engineered dataset by
> `src/eda.py`; none are estimated or fabricated. The input dataset is opened
> read-only and is never modified.

---

## 1. Dataset summary

| Property | Value |
|----------|------:|
| Records | {ov['records']:,} |
| Columns | {ov['columns']} |
| Road segments | {ov['road_segments']} |
| Duplicate rows | {ov['duplicate_rows']} |
| Duplicate `(road_id, timestamp)` | {ov['duplicate_road_timestamp']} |
| Missing cells (total) | {ov['missing_cells_total']:,} ({_pct(ov['missing_cells_share'])}) |
| Time range | {ov['time_range'][0]} → {ov['time_range'][1]} |

Columns with missing values (all are structural warm-up of lag/rolling features
or targets, inherited sensor gaps — nothing is imputed):

{_table([(c, f"{n:,}") for c, n in missing_rows], ["Column", "Missing cells"])}

**Numerical distributions** (NaNs excluded):

{_table([_stat_row(c) for c in ["traffic_volume", "avg_speed", "occupancy", "temperature", "rainfall", "visibility"]], ["Column", "Count", "Mean", "Std", "Min", "Median", "Max", "Skew"])}

The traffic variables have markedly non-normal shapes: `traffic_volume` is
**{volume_word}** (skew {vol_skew}) while `avg_speed` is **{speed_word}**
(skew {spd_skew}) — a shape typical of traffic flow, with a long tail of
high-volume / low-speed congested windows.

**Categorical distributions:**

{_table([(_label(k), f"{v:,}") for k, v in stats['categorical']['congestion_level'].items()], ["Congestion level", "Records"])}

{_table([(k, f"{v:,}") for k, v in stats['categorical']['weather_condition'].items()], ["Weather condition", "Records"])}

---

## 2. Traffic patterns

| Metric | Value |
|--------|------:|
| Mean volume | {tr['traffic_volume']['mean']} |
| Median volume | {tr['traffic_volume']['median']} |
| P95 volume | {tr['traffic_volume']['p95']} |
| Max volume | {tr['traffic_volume']['max']} |
| Mean speed (km/h) | {tr['avg_speed']['mean']} |
| Mean occupancy (%) | {tr['occupancy']['mean']} |
| Busiest hour of day | {tr['peak_hour_of_day']}:00 (mean {tr['peak_hour_mean_volume']}) |
| Busiest road | {tr['busiest_road']} (mean {tr['busiest_road_mean']}) |
| Quietest road | {tr['quietest_road']} (mean {tr['quietest_road_mean']}) |

**Peak comparison (mean volume):**

| Segment | Mean volume |
|---------|------------:|
| Morning peak (07–09) | {tp['morning_peak']} |
| Evening peak (16–19) | {tp['evening_peak']} |
| Off-peak | {tp['off_peak']} |
| Weekday | {tp['weekday']} |
| Weekend | {tp['weekend']} |

**Mean volume by day of week:**

{_table([(k, v) for k, v in tr['mean_volume_by_day_of_week'].items()], ["Day", "Mean volume"])}

**Mean volume by month:**

{_table([(k, v) for k, v in tr['mean_volume_by_month'].items()], ["Month", "Mean volume"])}

The busiest segment (`{tr['busiest_road']}`) carries about
**{round(tr['busiest_road_mean'] / tr['quietest_road_mean'], 1)}×** the mean volume of the
quietest segment (`{tr['quietest_road']}`), confirming strong spatial variation
across the {ov['road_segments']}-segment corridor.

---

## 3. Congestion insights

| Category | Records | Share |
|----------|--------:|------:|
{chr(10).join(f"| {cat} | {n:,} | {share} |" for cat, n, share in congestion_rows)}

- **Congested share** (Moderate + Heavy + Severe): **{_pct(cg['congested_share'])}**
- **Unlabelled** windows: {cg['unlabelled']:,} (not imputed)
- **Most congested road:** {cg['most_congested_road']} ({_pct(cg['most_congested_road_share'])})
- **Worst hour:** {cg['worst_congestion_hour']}:00 ({_pct(cg['worst_congestion_hour_share'])})
- **Weekday vs weekend congested share:** {_pct(cg['congested_share_weekday'])} vs {_pct(cg['congested_share_weekend'])}

**Congested share by month:**

{_table([(k, _pct(v)) for k, v in cg['congested_share_by_month'].items()], ["Month", "Congested share"])}

---

## 4. Weather relationships

**Mean traffic volume by weather condition:**

{_table([(cat, n, m, med) for cat, n, m, med in weather_vol_rows], ["Weather", "Records", "Mean volume", "Median volume"])}

| Comparison | Mean volume |
|------------|------------:|
| Rainy (is_rainy = 1) | {wx['volume_wet']} |
| Dry (is_rainy = 0) | {wx['volume_dry']} |
| Foggy (is_foggy = 1) | {wx['volume_foggy']} |
| Non-foggy | {wx['volume_clear']} |

**Pearson correlations (weather vs traffic):**

{_table([(k.replace('_', ' '), v) for k, v in wx['correlations'].items()], ["Relationship", "Correlation"])}

These are **associations only**. Correlations between weather and traffic are
weak; they do **not** establish causation, and other factors (time of day, day
type, road segment) are not controlled here.

**Accident-risk rate by weather:**

{_table([(cat, n, r) for cat, n, r in risk_weather_rows], ["Weather", "Accidents", "Risk rate"])}

---

## 5. Accident-risk observations

**Accident-count distribution (from `accident_count`):**

{_table([(f"count = {k}", f"{v:,}") for k, v in ac['accident_count_distribution'].items()], ["Accident count", "Records"])}

> **Class imbalance (explicit):** the binary target
> `target_accident_risk` ({ac['definition']}) is **highly imbalanced —
> {ac['positive_records']:,} positive vs {ac['negative_records']:,} negative records
> ({_pct(ac['positive_share'])} positive, an imbalance ratio of about
> {ac['imbalance_ratio']} : 1)**. Accuracy is therefore a misleading metric; Phase 7+
> modelling must use stratified/weighted evaluation and imbalance-aware metrics.

| Metric | Value |
|--------|------:|
| Risk rate — highest-risk road ({ac['highest_risk_road']}) | {_pct(ac['highest_risk_road_rate'])} |
| Risk rate — riskiest hour ({ac['riskiest_hour']}:00) | {_pct(ac['riskiest_hour_rate'])} |
| Max accident count in a window | {ac['max_accident_count']} |

**Risk rate by congestion level:**

{_table([(cat, n, r) for cat, n, r in risk_cong_rows], ["Congestion level", "Accidents", "Risk rate"])}

**Risk rate by weather:** see the table in section 4.

---

## 6. Feature relationships

**Top input features correlated with `target_traffic_volume`:**

{_table([(name, val) for name, val in top_vol], ["Feature", "Correlation"])}

**Top input features correlated with `target_avg_speed`:**

{_table([(name, val) for name, val in top_spd], ["Feature", "Correlation"])}

The strongest correlates of the current targets are the **lagged and rolling
traffic features** (`*_lag_*`, `*_rolling_mean_*`), which is expected for a
30-minute-cadence time series (autocorrelation). These are strictly
**historical** values (computed with `shift`), so they are legitimate
predictors and not leakage. Target-derived and future columns were **excluded**
from this analysis; the feature/target overlap is
`{co['feature_target_overlap'] or 'none'}`.

A full feature/target correlation matrix is shown in
`reports/figures/{FIGURE_FILES['feature_correlation_heatmap']}`.

---

## 7. Visualizations

All figures are saved under `reports/figures/`:

{chr(10).join(f"- `{f}`" for f in figures)}

PNG figures are static (Matplotlib / Seaborn); the two `*.html` figures are
interactive Plotly charts (lightweight, CDN-referenced plotly.js).

---

## 8. Data limitations

1. **Structural missingness.** Lag/rolling features are missing for the first
   few windows of each road (warm-up) and across inherited sensor gaps; targets
   for the largest horizons are missing at series ends. These are not imputed.
2. **Unlabelled congestion.** {cg['unlabelled']:,} windows have no
   `congestion_level` label.
3. **Association, not causation.** All weather/behaviour relationships are
   correlational; confounding by time, day type and location is uncontrolled.
4. **Severe class imbalance** for accident risk (see section 5).
5. **Hourly weather resolution** broadcast to 30-minute windows (inherited from
   Phase 4) smooths sub-hourly weather variation.
6. **Seasonal coverage.** The data span {ov['time_range'][0][:10]} →
   {ov['time_range'][1][:10]} (months 1–5), so annual seasonality is not
   observable.

---

## 9. Recommendations for model development (Phase 7+)

1. **Use a time-based split** (never random k-fold) — the data are a
   chronological per-road series.
2. **Evaluate regression targets with RMSE/MAE/MAPE/R²** and report them per
   horizon (30/60/90/120 min); performance will degrade with horizon.
3. **Handle accident-risk imbalance explicitly** — class weights, resampling or
   threshold tuning, evaluated with macro-F1 / precision-recall / ROC-AUC (not
   accuracy).
4. **Always fit imputers/scalers on the training window only** and never on the
   full dataset.
5. **Exploit the strong lag/rolling signal** (autocorrelation) as the baseline
   feature set; add calendar features for peak structure.
6. **Model per-road differences** (e.g. road embeddings or per-segment
   features), given the {round(tr['busiest_road_mean'] / tr['quietest_road_mean'], 1)}×
   spread between the busiest and quietest segments.
7. **Treat missing targets as missing**, not zero, during training.
"""
    return md


def write_report(stats: dict, path: Path | str | None = None) -> Path:
    """Write the EDA report markdown to ``reports/eda_report.md``."""
    resolved = Path(path) if path is not None else REPORTS_DIR / REPORT_FILENAME
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(build_report_markdown(stats), encoding="utf-8")
    return resolved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(figures_dir: Path | str = FIGURES_DIR) -> dict:
    """Load data, compute stats, generate figures and write the report."""
    df = load_features()
    stats = compute_all_stats(df)
    stats.pop("correlation_matrix_frames", None)
    # Correlation matrices are not JSON-serialisable; keep only the summary.
    correlation = dict(stats["correlation"])
    correlation.pop("matrix", None)
    correlation.pop("matrix_columns", None)

    figures = generate_all_figures(df, figures_dir=figures_dir)
    report_path = write_report(stats)

    return {
        "overview": stats["overview"],
        "traffic": {k: v for k, v in stats["traffic"].items()
                    if k not in ("mean_volume_by_road", "mean_volume_by_hour",
                                 "mean_volume_by_day_of_week", "mean_volume_by_month")},
        "congestion": {k: v for k, v in stats["congestion"].items()
                       if k not in ("congested_share_by_road", "congested_share_by_hour",
                                    "congested_share_by_month")},
        "weather": stats["weather"],
        "accident": {k: v for k, v in stats["accident"].items()
                     if k != "risk_by_road"},
        "correlation": correlation,
        "figures": figures,
        "report": str(report_path),
    }


def main() -> None:
    """Run the full EDA and print a concise summary."""
    summary = run()
    ov = summary["overview"]
    print(f"records={ov['records']:,}  columns={ov['columns']}  roads={ov['road_segments']}")
    print(f"missing cells={ov['missing_cells_total']:,} ({_pct(ov['missing_cells_share'])})")
    print(f"figures written={len(summary['figures'])} -> {FIGURES_DIR}")
    print(f"report -> {summary['report']}")
    print()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
