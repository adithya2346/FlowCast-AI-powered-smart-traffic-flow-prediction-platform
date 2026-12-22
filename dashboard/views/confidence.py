"""FlowCast dashboard - Prediction Confidence view (Phase 17).

VIEW 8 - how much the model's outputs can be trusted: the per-prediction
confidence scores, the +/-90% prediction interval (residual-based uncertainty),
the model-reliability evidence (empirical interval coverage, classifier scores)
and the historical prediction error. Every number is read from the prediction
manifest or recomputed on the untouched test split - nothing is fabricated.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards, status
from dashboard.utils import data, figures, theme


def render() -> None:
    """Render the Prediction Confidence view."""
    cards.section("Prediction confidence",
                  "Confidence scores, 90% uncertainty intervals and historical error.")

    try:
        roads = data.road_options()
        service = data.service()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Prediction engine unavailable: {exc}")
        return

    names = data.road_names()
    road_id = st.selectbox("Road segment", roads,
                           format_func=lambda r: f"{r} - {names.get(str(r), r)}",
                           key="conf_road")
    try:
        result = service.predict(road_id)
    except Exception as exc:
        cards.notice(f"Could not predict for {road_id}: {exc}")
        return
    status.record_prediction(result)

    current = result["current"]
    minutes = result["horizon_order"]
    horizons = result["horizons"]

    # --- confidence estimates --------------------------------------------
    cards.section("Confidence estimates", "Per-forecast confidence in [0, 1] (higher is better).")
    cards.kpi_row([
        {"label": "Volume (now)", "value": _pct(current.get("traffic_volume_confidence"))},
        {"label": "Speed (now)", "value": _pct(current.get("avg_speed_confidence"))},
        {"label": "Congestion (now)", "value": _pct(current.get("congestion_confidence"))},
        {"label": "Accident risk", "value": _pct(current.get("accident_risk_confidence"))},
    ])
    st.dataframe(
        pd.DataFrame([{
            "horizon": f"+{h}m",
            "volume_confidence": _pct(horizons[str(h)].get("traffic_volume_confidence")),
            "speed_confidence": _pct(horizons[str(h)].get("avg_speed_confidence")),
        } for h in minutes]),
        use_container_width=True, hide_index=True,
    )

    # --- prediction uncertainty ------------------------------------------
    cards.section("Prediction uncertainty",
                  "90% interval from the validation residual standard deviation (sigma) per horizon.")
    unc = _uncertainty_frame(manifest, minutes, horizons)
    if not unc.empty:
        st.dataframe(unc, use_container_width=True, hide_index=True)
        band_df = pd.DataFrame({
            "horizon": [f"+{h}m" for h in minutes],
            "volume": [horizons[str(h)]["traffic_volume"] for h in minutes],
            "lower": [horizons[str(h)]["traffic_volume"] - _half(manifest, "traffic_volume", h) for h in minutes],
            "upper": [horizons[str(h)]["traffic_volume"] + _half(manifest, "traffic_volume", h) for h in minutes],
        })
        st.plotly_chart(
            figures.confidence_band(band_df, x="horizon", y="volume", lower="lower", upper="upper",
                                    title="Volume forecast with 90% interval"),
            use_container_width=True,
        )

    # --- model reliability -----------------------------------------------
    _render_reliability(manifest)

    # --- historical prediction error -------------------------------------
    _render_historical_error()


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _render_reliability(manifest: dict) -> None:
    cards.section("Model reliability",
                  "Evidence that the confidence scores are meaningful, from the untouched test split.")
    cov = _coverage_table(manifest)
    cards.kpi_row([
        {"label": "Volume coverage@90%", "value": _coverage_summary(manifest, "traffic_volume")},
        {"label": "Speed coverage@90%", "value": _coverage_summary(manifest, "avg_speed")},
        {"label": "Accident ROC-AUC", "value": (manifest.get("accident_risk") or {}).get("roc_auc_test")},
        {"label": "Congestion derived acc.", "value": (manifest.get("congestion") or {}).get("derived_accuracy_test")},
    ])
    if not cov.empty:
        with st.expander("Interval coverage by horizon (target 0.90)"):
            st.dataframe(cov, use_container_width=True, hide_index=True)
    conf = manifest.get("confidence", {})
    cards.notice(f"Method: {conf.get('method', 'n/a')}. Sigma source: {conf.get('sigma_source', 'n/a')}. "
                 f"Validated by: {conf.get('validated_by', 'n/a')}.", accent=True)


def _render_historical_error() -> None:
    cards.section("Historical prediction error", "Residuals of the selected models on the test split.")
    benchmark = data.benchmark_manifest()
    info = (benchmark.get("tasks") or {}).get("traffic_volume", {})
    entries = info.get("entries") or []
    xgb = next((e for e in entries if e.get("name") == "xgboost"), None)
    if xgb and xgb.get("residuals"):
        r = xgb["residuals"]
        cards.kpi_row([
            {"label": "Mean residual", "value": r.get("mean")},
            {"label": "Residual std", "value": r.get("std")},
            {"label": "5th percentile", "value": r.get("p05")},
            {"label": "95th percentile", "value": r.get("p95")},
        ])
    try:
        y_true, y_pred = data.test_predictions("traffic_volume")
    except Exception as exc:
        cards.notice(f"Could not recompute test residuals: {exc}")
        return
    residuals = [p - t for t, p in zip(_thin(y_true, 4000), _thin(y_pred, 4000))]
    st.plotly_chart(figures.residual_hist(residuals, title="Test-split residual distribution"),
                    use_container_width=True)
    cards.notice(
        "Regression confidence is an empirical residual-based heuristic; it is a "
        "relative reliability signal, not a calibrated probability. A confidence of "
        "0.9 does not mean a 90% chance the value is exact.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _uncertainty_frame(manifest: dict, minutes: List[int], horizons: dict) -> pd.DataFrame:
    rows = []
    for metric in ("traffic_volume", "avg_speed"):
        for h in minutes:
            info = manifest.get("horizon_models", {}).get(f"{metric}_{h}min", {}) or {}
            sigma = info.get("sigma")
            half = _half(manifest, metric, h)
            pred = horizons[str(h)][metric]
            rows.append({
                "metric": metric,
                "horizon": f"+{h}m",
                "prediction": round(float(pred), 2),
                "sigma": None if sigma is None else round(float(sigma), 4),
                "interval_90": None if half is None else f"{pred - half:.1f} .. {pred + half:.1f}",
                "coverage_90": info.get("coverage_90"),
            })
    return pd.DataFrame(rows)


def _coverage_table(manifest: dict) -> pd.DataFrame:
    rows = []
    for key, info in (manifest.get("horizon_models") or {}).items():
        rows.append({"model": key, "sigma": info.get("sigma"), "coverage_90": info.get("coverage_90")})
    return pd.DataFrame(rows)


def _coverage_summary(manifest: dict, metric: str) -> Optional[float]:
    values = [
        info.get("coverage_90") for key, info in (manifest.get("horizon_models") or {}).items()
        if key.startswith(metric) and info.get("coverage_90") is not None
    ]
    return round(sum(values) / len(values), 3) if values else None


def _half(manifest: dict, metric: str, horizon: int) -> float:
    z = manifest.get("confidence", {}).get("z", 1.6449)
    sigma = (manifest.get("horizon_models", {}).get(f"{metric}_{horizon}min", {}) or {}).get("sigma") or 0.0
    return float(z) * float(sigma)


def _thin(values, n):
    total = len(values)
    if total <= n:
        return list(values)
    step = max(total // n, 1)
    return list(values[::step])


def _pct(value: Optional[float]) -> str:
    return "--" if value is None else f"{float(value) * 100:.0f}%"
