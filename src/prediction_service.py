"""FlowCast - Phase 12: prediction service (dashboard-facing facade).

A thin, reusable wrapper around :class:`src.prediction_engine.PredictionEngine`
that also knows how to read the engineered feature dataset. It exposes the small
API the dashboard needs:

* :meth:`PredictionService.roads` - the road segments available.
* :meth:`PredictionService.latest_snapshot` - the latest *observed* row per road.
* :meth:`PredictionService.observed` - the latest observed state for one road.
* :meth:`PredictionService.predict` / :meth:`predict_all` - structured forecasts.
* :meth:`PredictionService.status` - loaded-model information.

No real-time feed is implied: predictions are computed from historical engineered
features and are labelled as model outputs, never as live traffic.

Typical use::

    from src.prediction_service import PredictionService

    service = PredictionService()
    print(service.roads())
    result = service.predict("NL-007", horizon=60)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Allow ``python src/prediction_service.py`` as well as ``python -m src.prediction_service``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ml_models  # noqa: E402
from src.prediction_engine import (  # noqa: E402
    OBSERVED_COLUMNS,
    MissingInputError,
    PredictionEngine,
    UnknownSegmentError,
)

# Columns surfaced as "current available traffic information".
_DEFAULT_OBSERVED: tuple = OBSERVED_COLUMNS


class PredictionService:
    """Convenience layer combining the feature dataset with the prediction engine."""

    def __init__(
        self,
        engine: Optional[PredictionEngine] = None,
        *,
        features_path: Path | str | None = None,
        **engine_kwargs,
    ) -> None:
        self.engine = engine if engine is not None else PredictionEngine(**engine_kwargs)
        self.features_path = features_path
        self._features: Optional[pd.DataFrame] = None
        self._snapshot: Optional[pd.DataFrame] = None

    # -- data ---------------------------------------------------------------
    def features(self) -> pd.DataFrame:
        """Load (and cache) the Phase 5 engineered dataset, read-only."""
        if self._features is None:
            self._features = ml_models.load_features(self.features_path)
        return self._features

    def roads(self) -> List[str]:
        """Sorted list of road segment ids in the dataset."""
        return sorted(str(r) for r in self.features()["road_id"].unique())

    def latest_snapshot(self) -> pd.DataFrame:
        """Latest observed row per road segment (one row per segment)."""
        if self._snapshot is not None:
            return self._snapshot
        df = self.features()
        if "timestamp" not in df.columns:
            raise MissingInputError("feature dataset has no 'timestamp' column")
        ordered = df.assign(_fs_ts=pd.to_datetime(df["timestamp"], errors="coerce"))
        ordered = ordered.sort_values("_fs_ts")
        latest = ordered.groupby("road_id", sort=True).tail(1).copy()
        self._snapshot = latest.reset_index(drop=True)
        return self._snapshot

    def observed(self, road_id: str, *, columns=_DEFAULT_OBSERVED) -> dict:
        """Latest observed traffic state for one road segment."""
        snapshot = self.latest_snapshot()
        match = snapshot[snapshot["road_id"].astype(str) == str(road_id)]
        if match.empty:
            raise UnknownSegmentError(f"unknown road segment: {road_id}")
        row = match.iloc[0]
        present = [c for c in columns if c in snapshot.columns]
        return {c: _jsonable(row[c]) for c in present}

    # -- prediction ---------------------------------------------------------
    def predict(self, road_id: str, *, horizon: Optional[int] = None) -> dict:
        """Structured prediction for one road segment at its latest state.

        ``horizon`` is echoed back as ``selected_horizon`` when provided so the
        dashboard can highlight a single forecast horizon; every horizon is
        always returned under ``result['horizons']``.
        """
        snapshot = self.latest_snapshot()
        match = snapshot[snapshot["road_id"].astype(str) == str(road_id)]
        if match.empty:
            raise UnknownSegmentError(f"unknown road segment: {road_id}")

        result = self.engine.predict(match.iloc[0], road_id=str(road_id))
        result["observed"] = self.observed(road_id)
        if horizon is not None:
            if str(int(horizon)) not in result["horizons"]:
                raise MissingInputError(
                    f"unsupported horizon {horizon}; expected one of {result['horizon_order']}"
                )
            result["selected_horizon"] = int(horizon)
        return result

    def predict_all(self, *, horizon: Optional[int] = None) -> Dict[str, dict]:
        """Predict every road segment from its latest observed state."""
        snapshot = self.latest_snapshot()
        results: Dict[str, dict] = {}
        for road_id in sorted(snapshot["road_id"].astype(str).unique()):
            results[road_id] = self.predict(road_id, horizon=horizon)
        return results

    # -- status -------------------------------------------------------------
    def status(self) -> dict:
        """Summary of the loaded models and available data."""
        info = self.engine.model_info()
        try:
            info["n_roads"] = len(self.roads())
        except Exception:  # pragma: no cover - dataset not available
            info["n_roads"] = None
        info["features_path"] = str(self.features_path) if self.features_path else "default"
        return info


def _jsonable(value):
    """Convert numpy scalars/timestamps to JSON/pandas-friendly Python types."""
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    try:
        import numpy as _np

        if isinstance(value, _np.generic):
            return value.item()
    except Exception:  # pragma: no cover - numpy always present
        pass
    return value


def main() -> None:  # pragma: no cover - manual smoke check
    """Print a one-segment sample prediction as a smoke test."""
    service = PredictionService()
    status = service.status()
    print("roads:", status.get("n_roads"))
    print("horizons:", status.get("horizons"))
    road = service.roads()[0]
    result = service.predict(road, horizon=60)
    print(f"road={road} ts={result['timestamp']}")
    print("current:", {k: result["current"][k] for k in
                       ("traffic_volume", "avg_speed", "congestion_label", "travel_time_min")})
    print("horizons:", list(result["horizons"]))


if __name__ == "__main__":
    main()
