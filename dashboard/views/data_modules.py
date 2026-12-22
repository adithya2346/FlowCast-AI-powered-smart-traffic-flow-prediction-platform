"""FlowCast dashboard - Data & Reports modules (Phase 17).

The additional dashboard modules required by Phase 17:

1. dataset upload, 2. dataset validation, 3. data-quality summary,
4. model information, 5. a prediction interface, 6. report export,
7. CSV export, 8. PDF report generation.

The uploader validates a user-supplied CSV against the model's expected schema;
the built-in dataset is validated when nothing is uploaded. Exports are built
from the real manifests/predictions - nothing is fabricated.
"""

from __future__ import annotations

import io
from typing import List, Optional

import pandas as pd
import streamlit as st

from dashboard.components import cards, status
from dashboard.utils import data, exports


def render() -> None:
    """Render the Data & Reports view."""
    cards.section("Data & reports",
                  "Dataset upload / validation, data quality, model information, "
                  "a prediction interface, and report / CSV / PDF export.")

    tabs = st.tabs(["Upload & validation", "Data quality", "Model information",
                    "Prediction interface", "Reports & exports"])
    with tabs[0]:
        _upload_and_validation()
    with tabs[1]:
        _data_quality()
    with tabs[2]:
        _model_information()
    with tabs[3]:
        _prediction_interface()
    with tabs[4]:
        _reports_and_exports()


# ---------------------------------------------------------------------------
# 1 & 2 - Upload and validation
# ---------------------------------------------------------------------------
def _upload_and_validation() -> None:
    cards.section("Dataset upload")
    uploaded = st.file_uploader("Upload an engineered feature CSV", type=["csv"], key="dm_upload")
    if uploaded is not None:
        try:
            df = pd.read_csv(io.BytesIO(uploaded.getvalue()), low_memory=False)
        except Exception as exc:
            cards.notice(f"Could not read the uploaded file: {exc}")
            return
        cards.caption(f"Uploaded: {uploaded.name} - {len(df):,} rows x {df.shape[1]} columns")
        st.dataframe(df.head(20), use_container_width=True)
    else:
        cards.notice("No file uploaded - validating the built-in FlowCast dataset instead.", accent=True)
        try:
            df = data.features()
        except Exception as exc:
            cards.notice(f"Built-in dataset unavailable: {exc}")
            return

    cards.section("Dataset validation")
    report = _validate(df)
    cards.kpi_row([
        {"label": "Rows", "value": report["n_rows"]},
        {"label": "Columns", "value": report["n_cols"]},
        {"label": "Segments", "value": report["n_segments"]},
        {"label": "Expected features present", "value": f"{report['n_features_present']}/{report['n_features_expected']}"},
    ])
    pills = [
        ("road_id present" if report["has_road_id"] else "road_id MISSING",
         "#4c9aff" if report["has_road_id"] else "#e74c3c"),
        ("timestamp present" if report["has_timestamp"] else "timestamp MISSING",
         "#4c9aff" if report["has_timestamp"] else "#e74c3c"),
        (f"{report['n_missing_cells']:,} missing cells",
         "#f1c40f" if report["n_missing_cells"] else "#2ecc71"),
    ]
    cards.pill_row(pills)
    if report["missing_features"]:
        cards.notice("Missing model features: " + ", ".join(report["missing_features"][:12]) +
                     (" ..." if len(report["missing_features"]) > 12 else ""))
    else:
        cards.notice("All expected model feature columns are present.", accent=True)


def _validate(df: pd.DataFrame) -> dict:
    manifest = data.prediction_manifest()
    expected = list(manifest.get("feature_columns", []))
    present = [c for c in expected if c in df.columns]
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_segments": int(df["road_id"].nunique()) if "road_id" in df.columns else 0,
        "has_road_id": "road_id" in df.columns,
        "has_timestamp": "timestamp" in df.columns,
        "n_features_expected": len(expected),
        "n_features_present": len(present),
        "missing_features": [c for c in expected if c not in df.columns],
        "n_missing_cells": int(df.isna().sum().sum()),
    }


# ---------------------------------------------------------------------------
# 3 - Data quality summary
# ---------------------------------------------------------------------------
def _data_quality() -> None:
    try:
        df = data.features()
    except Exception as exc:
        cards.notice(f"Dataset unavailable: {exc}")
        return
    ds = data.dataset_status(df)

    cards.section("Data quality summary", f"Source: {ds['path']}")
    cards.kpi_row([
        {"label": "Records", "value": ds["n_records"]},
        {"label": "Columns", "value": ds["n_columns"]},
        {"label": "Road segments", "value": ds["n_segments"]},
        {"label": "Missing cells", "value": ds["missing_pct"], "unit": "%"},
    ])
    cards.caption(f"Coverage: {_short(ds['start'])} to {_short(ds['end'])}")

    missing = (df.isna().mean().sort_values(ascending=False).head(15) * 100).round(2)
    missing = missing[missing > 0].rename("missing_pct").reset_index().rename(columns={"index": "column"})
    if not missing.empty:
        cards.section("Most incomplete columns")
        st.dataframe(missing, use_container_width=True, hide_index=True)
    else:
        cards.notice("No missing values detected.", accent=True)

    duplicates = int(df.duplicated(subset=["road_id", "timestamp"]).sum()) \
        if {"road_id", "timestamp"}.issubset(df.columns) else None
    cards.kpi_row([
        {"label": "Duplicate (road, time) rows", "value": duplicates},
        {"label": "Unique timestamps", "value": int(pd.to_datetime(df["timestamp"], errors="coerce").nunique())
         if "timestamp" in df.columns else None},
        {"label": "Numeric columns", "value": int(df.select_dtypes("number").shape[1])},
    ])


# ---------------------------------------------------------------------------
# 4 - Model information
# ---------------------------------------------------------------------------
def _model_information() -> None:
    cards.section("Model information")
    try:
        info = data.model_status()
        manifest = data.prediction_manifest()
    except Exception as exc:
        cards.notice(f"Model metadata unavailable: {exc}")
        return

    cards.kpi_row([
        {"label": "Forecast horizons", "value": len(info.get("horizons") or []),
         "delta": " / ".join(f"{h}m" for h in (info.get("horizons") or []))},
        {"label": "Current-window models", "value": len(info.get("current_models") or [])},
        {"label": "Horizon models", "value": len(info.get("horizon_models") or [])},
        {"label": "Road segments", "value": info.get("n_segments")},
    ])

    cards.section("Selected models", "The exact models the prediction engine serves.")
    rows = []
    for task, entry in (manifest.get("current_models") or {}).items():
        detail = entry.get("sigma") if task != "congestion" else (entry.get("val") or {}).get("n")
        rows.append({"task": task, "model_file": entry.get("file"), "target": entry.get("target"),
                     "val_detail": detail})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    cc = manifest.get("congestion", {})
    if cc:
        cards.section("Congestion derivation")
        st.dataframe(pd.DataFrame(
            [{"congestion_level": k, "speed_centre_kmh": v} for k, v in (cc.get("speed_centres") or {}).items()]),
            use_container_width=True, hide_index=True)
        cards.caption(f"Method: {cc.get('method')} | derived test accuracy: {cc.get('derived_accuracy_test')}")

    cards.section("Limitations")
    for line in data.engine_limitations():
        cards.caption(f"- {line}")
    status.disclaimer()


# ---------------------------------------------------------------------------
# 5 - Prediction interface
# ---------------------------------------------------------------------------
def _prediction_interface() -> None:
    cards.section("Prediction interface", "Run a forecast for a chosen segment and horizon.")
    try:
        service = data.service()
        roads = data.road_options()
    except Exception as exc:
        cards.notice(f"Prediction engine unavailable: {exc}")
        return
    names = data.road_names()
    horizons = list(data.prediction_manifest().get("horizons", [30, 60, 90, 120]))

    with st.form("dm_predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            road_id = st.selectbox("Road segment", roads,
                                   format_func=lambda r: f"{r} - {names.get(str(r), r)}")
        with c2:
            horizon = st.selectbox("Horizon (min)", horizons, index=horizons.index(60) if 60 in horizons else 0,
                                   format_func=lambda h: f"+{h} min")
        submitted = st.form_submit_button("Predict")

    if not submitted:
        return
    try:
        result = service.predict(road_id, horizon=horizon)
    except Exception as exc:
        cards.notice(f"Prediction failed: {exc}")
        return
    status.record_prediction(result)
    frame = _prediction_frame(result)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button("Download this prediction (CSV)", data=exports.to_csv_bytes(frame),
                       file_name=f"flowcast_prediction_{road_id}.csv", mime="text/csv")


def _prediction_frame(result: dict) -> pd.DataFrame:
    rows = []
    current = result["current"]
    rows.append({"point": "now", "traffic_volume": round(current["traffic_volume"], 1),
                 "avg_speed": round(current["avg_speed"], 2), "congestion": current["congestion_label"],
                 "travel_time_min": _round(current.get("travel_time_min")),
                 "volume_confidence": _round(current.get("traffic_volume_confidence")),
                 "accident_risk": _round(current.get("accident_risk_probability"))})
    for h in result["horizon_order"]:
        f = result["horizons"][str(h)]
        rows.append({"point": f"+{h}m", "traffic_volume": round(f["traffic_volume"], 1),
                     "avg_speed": round(f["avg_speed"], 2), "congestion": f["congestion_label"],
                     "travel_time_min": _round(f.get("travel_time_min")),
                     "volume_confidence": _round(f.get("traffic_volume_confidence")),
                     "accident_risk": None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6, 7, 8 - Reports & exports
# ---------------------------------------------------------------------------
def _reports_and_exports() -> None:
    cards.section("Reports & exports",
                  "Generate a Markdown or PDF summary report and download tabular data as CSV.")

    sections = _report_sections()
    meta = _report_meta()

    c1, c2 = st.columns(2)
    with c1:
        md = exports.render_markdown("FlowCast - Dashboard Report", sections,
                                     subtitle="Generated from the historical dataset and persisted models",
                                     meta=meta)
        st.download_button("Download Markdown report", data=md.encode("utf-8"),
                           file_name="flowcast_report.md", mime="text/markdown")
    with c2:
        try:
            pdf = exports.render_pdf("FlowCast - Dashboard Report", sections,
                                     subtitle="Generated from the historical dataset and persisted models",
                                     meta=meta)
            st.download_button("Download PDF report", data=pdf,
                               file_name="flowcast_report.pdf", mime="application/pdf")
        except Exception as exc:
            cards.notice(f"PDF generation failed: {exc}")

    cards.section("CSV export")
    try:
        summary = data.road_summary()
        st.download_button("Download road summary (CSV)", data=exports.to_csv_bytes(summary),
                           file_name="flowcast_road_summary.csv", mime="text/csv")
    except Exception as exc:
        cards.notice(f"Road summary unavailable: {exc}")
    try:
        preds = _predictions_csv()
        if preds is not None:
            st.download_button("Download current forecasts, all segments (CSV)",
                               data=exports.to_csv_bytes(preds),
                               file_name="flowcast_forecasts.csv", mime="text/csv")
    except Exception as exc:
        cards.notice(f"Forecast export unavailable: {exc}")

    if not exports.has_png_export():
        cards.notice("Static chart image export is unavailable (optional 'kaleido' package not installed); "
                     "Markdown and PDF reports are unaffected.", accent=True)


def _report_sections() -> List[exports.ReportSection]:
    sections: List[exports.ReportSection] = []
    try:
        ds = data.dataset_status()
        sections.append(exports.ReportSection(
            "Dataset", lines=[
                f"Records: {ds['n_records']:,}",
                f"Road segments: {ds['n_segments']}",
                f"Columns: {ds['n_columns']}",
                f"Missing cells: {ds['missing_pct']}%",
                f"Coverage: {_short(ds['start'])} to {_short(ds['end'])}",
            ]))
    except Exception:
        pass
    try:
        ms = data.model_status()
        sections.append(exports.ReportSection(
            "Models", lines=[
                f"Forecast horizons: {', '.join(f'{h}m' for h in (ms.get('horizons') or []))}",
                f"Current-window models: {len(ms.get('current_models') or [])}",
                f"Horizon models: {len(ms.get('horizon_models') or [])}",
                f"Accident ROC-AUC (test): {ms.get('accident_roc_auc')}",
            ]))
    except Exception:
        pass
    try:
        sections.append(exports.ReportSection(
            "Road summary (observed means)", table=data.road_summary().head(25)))
    except Exception:
        pass
    try:
        sections.append(exports.ReportSection(
            "Current forecasts (all segments)",
            table=_predictions_csv().head(25) if _predictions_csv() is not None else None))
    except Exception:
        pass
    return sections


def _report_meta() -> dict:
    try:
        ds = data.dataset_status()
        return {"generated_from": ds["path"], "records": f"{ds['n_records']:,}"}
    except Exception:
        return {}


def _predictions_csv() -> Optional[pd.DataFrame]:
    forecasts = data.forecast_all()
    if not forecasts:
        return None
    rows = []
    for road_id, res in sorted(forecasts.items()):
        current = res["current"]
        row = {"road_id": road_id, "traffic_volume_now": round(current["traffic_volume"], 1),
               "avg_speed_now": round(current["avg_speed"], 2),
               "congestion_now": current["congestion_label"],
               "accident_risk": _round(current.get("accident_risk_probability"))}
        for h in res["horizon_order"]:
            f = res["horizons"][str(h)]
            row[f"volume_+{h}m"] = round(f["traffic_volume"], 1)
            row[f"speed_+{h}m"] = round(f["avg_speed"], 2)
            row[f"congestion_+{h}m"] = f["congestion_label"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _round(value):
    return None if value is None else round(float(value), 4)


def _short(value) -> str:
    if value is None:
        return "--"
    text = str(value)
    return text[:16].replace("T", " ") if len(text) > 16 else text
