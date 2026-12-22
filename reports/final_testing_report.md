# FlowCast — Final System Testing Report (Phase 18)

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Scope:** Northline Corridor (25 road segments, 30-minute grain)
**Phase:** 18 — Comprehensive system testing
**Date:** 2026-12-22

---

## 1. Test environment

| Item | Value |
|---|---|
| OS | Windows |
| Python | 3.11 (`.venv`) |
| Test runner | `unittest` (discovery) |
| Command | `.venv\Scripts\python.exe -m unittest discover -s tests -v` |
| Dataset | `data/processed/flowcast_features.csv` — 176,701 rows × 96 columns |
| Model bundle | `models/final/…` (Phase 12 prediction engine) |

The dashboard is additionally exercised headlessly with
`streamlit.testing.v1.AppTest`, so every view is imported and rendered inside the
test process without needing a running browser session.

---

## 2. Test inventory

| Test module | Phase | Area covered |
|---|---|---|
| `test_ingest.py` | 1 | Raw dataset loading, dimensions, error handling, raw-file integrity |
| `test_clean.py` | 2 | Date/datetime standardization, duplicates, invalid measurements, missing values, weather + vehicle-distribution parsing |
| `test_integrate.py` | 3 | Join-key standardization, weather/calendar matching, duplicate-join prevention, row preservation, input immutability |
| `test_features.py` | 5 | Contract features/targets, cyclical encoding, lags, rolling windows, calendar & weather features, future targets, **no leakage** |
| `test_ml_models.py` | 6–7 | Feature selection, metrics, pipeline persistence, chronological split, real-data training/prediction finiteness |
| `test_optimization.py` | 8 | Chronological grouped CV, search spaces/pipelines, imbalance handling, importance, persistence, real-subset end-to-end |
| `test_benchmark.py` | 11 | Contender comparison, residual statistics, timing, verdicts, report sections |
| `test_prediction_engine.py` | 12 | Derived quantities, confidence function, engine loading, multi-horizon predictions, service facade |
| `test_dashboard_utils.py` | 13 | Data accessors/aggregations, figure builders, exports (CSV/Markdown/PDF), navigation registry |
| `test_system_integration.py` | 18 | **Whole-system**: data validation, model+engine integration, dashboard render, performance |

---

## 3. Results summary

```
Ran 237 tests
OK
```

All tests pass. The suite is deterministic (fixed seeds) and completes in a few
minutes on CPU.

### Coverage by testing area (Phase 18 requirements)

| Required area | Where verified | Result |
|---|---|---|
| Data ingestion | `test_ingest.py` | Pass |
| Data cleaning | `test_clean.py` | Pass |
| Data integration | `test_integrate.py` | Pass |
| Feature engineering | `test_features.py` | Pass |
| Data validation | `test_system_integration.TestDataValidation` | Pass |
| Classical ML | `test_ml_models.py`, `test_optimization.py` | Pass |
| Deep learning | `test_benchmark.py` (Phase 10/11 artifacts) | Pass |
| Prediction engine | `test_prediction_engine.py`, `test_system_integration.TestPredictionIntegration` | Pass |
| Dashboard | `test_dashboard_utils.py`, `test_system_integration.TestDashboardViews` | Pass |
| Integration / end-to-end | `test_system_integration.py` | Pass |
| Performance | `test_system_integration.TestPerformance` | Pass |

---

## 4. Data validation results

- **Dataset integrity:** 176,701 rows, 25 segments, no missing timestamps; every
  row carries a `road_id` and `timestamp`.
- **No target leakage:** the 48 engineered `FEATURE_COLUMNS` and the persisted
  model feature list are disjoint from `TARGET_COLUMNS` (asserted in
  `test_features.py` and `test_system_integration.py`).
- **Chronological split:** 70 / 15 / 15 by unique timestamp; train ends strictly
  before validation starts, validation ends strictly before test starts, and the
  three masks cover every row exactly once.

| Split | Timestamps | Rows | Window |
|---|---|---|---|
| Train | 5,073 | 123,716 | 2025-01-01 → 2025-04-16 16:00 |
| Validation | 1,087 | 26,482 | 2025-04-16 16:30 → 2025-05-09 07:30 |
| Test | 1,088 | 26,503 | 2025-05-09 08:00 → 2025-05-31 23:30 |

> Coverage is January–May only; there is no autumn/winter seasonality in the data.

---

## 5. Model evaluation summary (test split)

| Task | Primary metric | Value | Notes |
|---|---|---|---|
| Traffic volume (now) | R² / RMSE / MAE / MAPE | 0.9623 / 56.08 / 38.08 / 8.89 % | XGBoost |
| Average speed (now) | R² / RMSE / MAE / MAPE | 0.9130 / 3.47 / 2.66 / 8.59 % | XGBoost |
| Congestion (current) | Accuracy / macro-F1 | 0.8652 / 0.7602 | 4-class classifier |
| Congestion (derived, speed→class) | Accuracy | 0.9129 | from predicted speed |
| Accident risk | ROC-AUC / Avg-precision | 0.5263 / 0.0126 | **near-random; see limitations** |

**Multi-horizon forecasts** (independent horizon regressors):

| Horizon | Volume R² | Speed R² | Volume coverage@90% |
|---|---|---|---|
| +30 min | 0.9622 | 0.9098 | 0.898 |
| +60 min | 0.9607 | 0.9073 | 0.896 |
| +90 min | 0.9609 | 0.9063 | 0.900 |
| +120 min | 0.9597 | 0.9051 | 0.901 |

**Deep learning benchmark:** a from-scratch GRU is the best overall model,
improving on the best classical model (XGBoost) by **3.13 % (volume)** and
**1.23 % (speed)** on the test split; the shipped engine uses the tuned XGBoost
models for speed and stability (deep learning is documented in
`reports/deep_learning_report.md` and `reports/model_benchmark_report.md`).

**Confidence calibration:** the ±90 % interval achieves empirical coverage of
≈ 0.896–0.901 across horizons (target 0.90), i.e. the uncertainty band is
well-calibrated on unseen data.

---

## 6. Dashboard verification

All nine required views render headlessly without error (`AppTest`), and the
navigation registry contains every required key:

1. Live prediction 2. Historical trends 3. Congestion heatmap 4. Road comparison
5. Model performance 6. Feature importance 7. Forecast visualization
8. Prediction confidence 9. Weather vs traffic

Plus: Overview landing page, Data & Reports modules (upload, validation,
data-quality summary, model information, prediction interface, CSV export,
Markdown report, PDF report).

---

## 7. Performance results

Measured in `test_system_integration.TestPerformance` (generous bounds; flags
only real regressions):

| Measurement | Observed | Bound |
|---|---|---|
| Model-bundle load | « 60 s | < 60 s |
| Per-prediction latency (warm) | « 2 s | < 2 s |

Prediction for a segment returns the current window plus all four horizons in a
single call; `predict_all()` covers all 25 segments with finite outputs.

---

## 8. Defects found and resolved during Phase 18

| # | Location | Issue | Resolution |
|---|---|---|---|
| 1 | `dashboard/views/live_prediction.py` | `data.timeline(road_id)` passed the value positionally into the `df` slot (the helper's `road_id` is keyword-only) — raised at render time | Changed to `data.timeline(road_id=road_id)` |
| 2 | `tests/test_optimization.py::test_all_rows_of_a_timestamp_share_a_side` | Asserted full row coverage per fold, which is wrong for an expanding window | Re-asserted the intended property (a timestamp's rows never straddle train/validation) |
| 3 | `tests/test_optimization.py::test_congestion_ablation_variants` | Iterated a set of strings as if they were dicts (`v["variant"]`) | Iterate the names directly |

No defects remain open in the tested surface.

---

## 9. Known limitations (by design, documented)

1. Future congestion labels do not exist; future congestion is derived from the
   predicted speed's nearest training class centre.
2. Accident risk has only a current-window target and its test ROC-AUC (0.5263)
   is close to random — it is surfaced as a *relative* indicator, not a reliable
   probability.
3. Regression confidence is an empirical residual-based heuristic, not a
   calibrated probability.
4. Seasonal coverage is January–May only.
5. Static chart-image export needs the optional `kaleido` package (not
   installed); Markdown and PDF reports are unaffected.

---

## 10. PRD acceptance checklist

| # | Acceptance criterion | Status |
|---|---|---|
| 1 | Integrates traffic, weather and calendar sources into one analysis-ready dataset | ✅ |
| 2 | Documents and repairs real data-quality defects reproducibly | ✅ (`reports/data_quality.md`) |
| 3 | Forecasts traffic volume and average speed 30–120 minutes ahead | ✅ (R² 0.96 / 0.91) |
| 4 | Classifies congestion level per segment/window | ✅ (acc 0.87) |
| 5 | Estimates travel time from predicted flow/speed and segment length | ✅ |
| 6 | Scores accident risk as a probability (with honesty caveat) | ⚠️ near-random, documented |
| 7 | Attaches a confidence estimate to every forecast | ✅ (coverage ≈ 0.90) |
| 8 | Trains a recurrent sequence model from scratch and benchmarks it | ✅ (GRU, best overall) |
| 9 | Time-aware evaluation with correct metric per task | ✅ |
| 10 | Interactive dashboard with the nine required views | ✅ (all render) |
| 11 | Report / CSV / PDF export from the dashboard | ✅ |
| 12 | Reproducible end-to-end with a passing test suite | ✅ (237 tests OK) |

---

## 11. How to reproduce

```powershell
# Activate the environment
.\.venv\Scripts\Activate.ps1

# Run the full test suite
python -m unittest discover -s tests -v

# Launch the dashboard
streamlit run dashboard/app.py
```
