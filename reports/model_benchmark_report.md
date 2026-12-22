# FlowCast — Phase 11: Classical vs Deep-Learning Benchmark Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 11 — Deep-Learning Benchmarking
**Input dataset:** `data/processed/flowcast_features.csv`
**Classical models:** `models/classical/`, `models/optimized/` (Phase 7/8 configs)
**Deep-learning models:** `models/deep_learning/` (Phase 10 architecture/config)
**Module:** `src/benchmark.py`
**Device:** CPU (PyTorch 2.16.0+cpu)

> All metrics are computed from the actual engineered dataset on identical
> chronological test rows. No number is estimated or fabricated. Earlier-phase
> artifacts are never modified. Training/inference times are measured on this
> machine and are indicative, not absolute.

---

## 1. Objective & method

1. Compare **XGBoost**, **Random Forest**, **LSTM** and **GRU** per regression
   task.
2. Evaluate every contender on **equivalent chronological test rows** and a
   **comparable target definition**.
3. Report MAE, RMSE, R2 and MAPE, plus **training** and **inference** time.
4. Analyse prediction errors and produce actual-vs-predicted and residual plots.
5. Identify the best model per task and state honestly whether deep learning
   genuinely improves performance.

## 2. Fair-comparison protocol

Sequence models can only score rows with a gap-free 12-step
history, which is a subset of the full test split. To avoid an unfair advantage,
the classical contenders are evaluated on **exactly the same test rows** (the
window-end rows). Every model therefore predicts the same target column at the
same timestamp/segment for the same 19,152 (traffic_volume) / 19,163 (avg_speed) rows.

Both families retrain from scratch on the identical training split:
classical pipelines with the fixed Phase 7 hyper-parameters, deep-learning
models with the Phase 10 architecture/config. Preprocessing is fitted on the
training split only (classical: inside each pipeline; DL: on training windows).

## 3. Chronological split (unchanged)

| Split | Share | Timestamps | Start | End |
|---|---|---|---|---|
| Train | 70% | 5073 | 2025-01-01 00:00:00 | 2025-04-16 16:00:00 |
| Validation | 15% | 1087 | 2025-04-16 16:30:00 | 2025-05-09 07:30:00 |
| Test | 15% | 1088 | 2025-05-09 08:00:00 | 2025-05-31 23:30:00 |

## 4. Contenders

| Model | Family |
|---|---|
| XGBoost | classical |
| Random Forest | classical |
| LSTM | deep_learning |
| GRU | deep_learning |

Congestion is excluded: Phase 10 produced no deep-learning congestion model, so
the classifier benchmark remains classical (see Phases 7–9).

## 5. Per-task results

### 5.1 traffic_volume (`target_traffic_volume`)

All contenders evaluated on the **same 19,152 chronological test rows**:

| Model | Family | MAE | RMSE | R2 | MAPE | Train (s) | Infer (s) | ms/1k |
|---|---|---|---|---|---|---|---|---|
| XGBoost | classical | 37.8506 | 55.8859 | 0.9626 | 0.0887 | 9.55 | 0.0542 | 0.003 |
| Random Forest | classical | 41.3574 | 61.0442 | 0.9554 | 0.0979 | 29.25 | 0.1104 | 0.006 |
| LSTM | deep_learning | 37.3243 | 54.5007 | 0.9644 | 0.0899 | 177.75 | 0.0986 | 0.005 |
| GRU **(best)** | deep_learning | 37.1371 | 54.1376 | 0.9649 | 0.0899 | 159.08 | 0.3312 | 0.017 |

**Best model:** `GRU` (deep_learning) — test RMSE
54.1376.

**Classical vs deep learning (best of each family, test RMSE):**

| Family | Model | Test RMSE |
|---|---|---|
| Best classical | XGBoost | 55.8859 |
| Best deep learning | GRU | 54.1376 |
| DL improvement vs classical | — | +3.13% |

**Residual analysis (best model):** mean -2.0862,
median -3.3802, std 54.0974,
5–95% [-87.6394, 90.2528].

Largest test errors (best model):

| Timestamp | Road | Actual | Predicted | Residual |
|---|---|---|---|---|
| 2025-05-20 17:30:00 | NL-002 | 1,477.000 | 1,108.882 | 368.118 |
| 2025-05-22 10:00:00 | NL-002 | 924.000 | 1,273.343 | -349.343 |
| 2025-05-26 09:00:00 | NL-019 | 895.000 | 1,231.278 | -336.278 |
| 2025-05-22 18:30:00 | NL-008 | 1,067.000 | 1,400.192 | -333.192 |
| 2025-05-16 09:30:00 | NL-002 | 1,389.000 | 1,068.878 | 320.122 |

### 5.2 avg_speed (`target_avg_speed`)

All contenders evaluated on the **same 19,163 chronological test rows**:

| Model | Family | MAE | RMSE | R2 | MAPE | Train (s) | Infer (s) | ms/1k |
|---|---|---|---|---|---|---|---|---|
| XGBoost | classical | 2.6516 | 3.4538 | 0.9130 | 0.0849 | 13.79 | 0.0575 | 0.003 |
| Random Forest | classical | 2.6718 | 3.4870 | 0.9113 | 0.0845 | 32.74 | 0.1308 | 0.007 |
| LSTM | deep_learning | 2.6342 | 3.4252 | 0.9145 | 0.0830 | 189.13 | 0.1174 | 0.006 |
| GRU **(best)** | deep_learning | 2.6234 | 3.4113 | 0.9151 | 0.0824 | 268.02 | 0.1644 | 0.009 |

**Best model:** `GRU` (deep_learning) — test RMSE
3.4113.

**Classical vs deep learning (best of each family, test RMSE):**

| Family | Model | Test RMSE |
|---|---|---|
| Best classical | XGBoost | 3.4538 |
| Best deep learning | GRU | 3.4113 |
| DL improvement vs classical | — | +1.23% |

**Residual analysis (best model):** mean 0.1001,
median 0.1037, std 3.4098,
5–95% [-5.5024, 5.5162].

Largest test errors (best model):

| Timestamp | Road | Actual | Predicted | Residual |
|---|---|---|---|---|
| 2025-05-26 09:00:00 | NL-019 | 33.600 | 15.546 | 18.054 |
| 2025-05-28 09:00:00 | NL-007 | 34.600 | 16.850 | 17.750 |
| 2025-05-26 07:30:00 | NL-003 | 43.000 | 26.138 | 16.862 |
| 2025-05-22 10:00:00 | NL-002 | 30.900 | 14.493 | 16.407 |
| 2025-05-22 07:30:00 | NL-013 | 28.500 | 12.195 | 16.305 |

## 6. Timing comparison

Training time is wall-clock to fit on the training split; inference time is the
fastest of 3 predictions of the full matched test set.
`ms/1k` is inference milliseconds per 1,000 predictions.

| Task | Best DL | Best classical | Classical RMSE | DL RMSE | DL Δ | Overall best |
|---|---|---|---|---|---|---|
| traffic_volume | GRU | XGBoost | 55.8859 | 54.1376 | +3.13% | GRU |
| avg_speed | GRU | XGBoost | 3.4538 | 3.4113 | +1.23% | GRU |

Deep-learning reproduction check (retrained test RMSE vs the saved Phase 10
manifest; a near-zero delta confirms the Phase 10 numbers are reproduced):

| Task | Model | Phase 10 RMSE | Reproduced RMSE | Delta |
|---|---|---|---|---|
| traffic_volume | LSTM | 54.5007 | 54.5007 | 0.0000 |
| traffic_volume | GRU | 54.1376 | 54.1376 | 0.0000 |
| avg_speed | LSTM | 3.4252 | 3.4252 | 0.0000 |
| avg_speed | GRU | 3.4113 | 3.4113 | -0.0000 |

## 7. Does deep learning genuinely help?

**Verdict: deep learning genuinely helps for at least one task.** At least one recurrent model reduces test RMSE by ≥1% over the best classical model, which is large enough to be worth the extra training/inference cost for that task; the remaining task(s) show only marginal gains.

- **traffic_volume**: best deep learning (`GRU`, RMSE 54.1376) improves on the best classical model (`XGBoost`, RMSE 55.8859) by +3.13% test RMSE.
- **avg_speed**: best deep learning (`GRU`, RMSE 3.4113) improves on the best classical model (`XGBoost`, RMSE 3.4538) by +1.23% test RMSE.

## 8. Visualizations

- `traffic_volume_predicted_vs_actual.png` — traffic_volume — predicted vs actual (all models, test)
- `traffic_volume_residuals.png` — traffic_volume — residuals vs predicted (all models, test)
- `traffic_volume_rmse_comparison.png` — traffic_volume — test RMSE by model
- `traffic_volume_timeseries.png` — traffic_volume — actual vs predictions over time
- `avg_speed_predicted_vs_actual.png` — avg_speed — predicted vs actual (all models, test)
- `avg_speed_residuals.png` — avg_speed — residuals vs predicted (all models, test)
- `avg_speed_rmse_comparison.png` — avg_speed — test RMSE by model
- `avg_speed_timeseries.png` — avg_speed — actual vs predictions over time
- `timing_comparison.png` — training and inference time by model and task

## 9. Saved artifacts

The benchmark-selected deep-learning model per task is saved under
`models/final/deep_learning/`:

- `models/final/deep_learning/traffic_volume/gru.pt` — traffic_volume (GRU)
- `models/final/deep_learning/avg_speed/gru.pt` — avg_speed (GRU)

A `models/final/benchmark_manifest.json` records per-contender metrics, timings
and the selected models. Phase 7/8/9/10 artifacts are left untouched.

## 10. Leakage safeguards

1. **Feature contract** — inputs are exactly `features.FEATURE_COLUMNS`,
   disjoint from every target (asserted).
2. **Chronological split** — the same `src.ml_models.time_split` boundaries as
   Phases 7–10; no random splitting.
3. **Training-only preprocessing** — imputation/scaling are fitted on the
   training split only.
4. **Matched test rows** — all contenders use the identical held-out test rows
   and target values.

## 11. Limitations & observations

1. **Timing is machine-specific** (CPU-only here); relative order matters more
   than absolute seconds.
2. **Regenerative retraining** — contenders are retrained for timing; DL metrics
   reproduce Phase 10 (checked in the manifest).
3. **Regression scope only** — congestion stays classical.
4. **Present-window target** — 30/60/90/120-minute future horizons are handled
   by the prediction engine (Phase 12), not here.
5. **Seasonal coverage** is Jan–May only.

## 12. Recommendation

- **traffic_volume:** `gru` (deep_learning).
- **avg_speed:** `gru` (deep_learning).

The selection follows the measured test RMSE on the shared
test rows; the classical model remains a strong, cheaper fallback and the
prediction engine (Phase 12) can load either family.
