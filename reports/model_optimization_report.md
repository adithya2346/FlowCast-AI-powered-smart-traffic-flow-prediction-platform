# FlowCast — Phase 8: Classical ML Model Optimization Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 8 — Classical ML Model Optimization
**Input dataset:** `data/processed/flowcast_features.csv`
**Baseline (Phase 7):** `models/classical/` + `reports/classical_ml_baseline_report.md`
**Optimization module:** `src/optimize.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset. No number is
> estimated or fabricated. Phase 7 baseline artifacts are read-only and are
> **never modified**. No deep-learning model, no dashboard, no random
> train/test splitting and no test-data tuning are used.

---

## 1. Optimization strategy

1. **Baseline review** - the best Phase 7 model per task was read from
   `models/classical/manifest.json`.
2. **Identical chronological split** - Phase 7's `src.ml_models.time_split`
   is reused verbatim (same 70/15/15 timestamp boundaries).
3. **Controlled search** - one `RandomizedSearchCV` per task/family with a
   **chronological, timestamp-grouped** expanding-window CV
   (`TimestampGroupTimeSeriesSplit`). Tuning sees only the training
   split; the model is chosen on the validation split.
4. **Feature importance** - built-in importance (XGBoost gain / Random Forest
   impurity) plus permutation importance computed **on the validation split
   only**.
5. **Comparison & selection** - baseline and optimized validation metrics are
   compared; the optimized model is kept only where it genuinely helps.
6. **Test set held out** until the final selected model is fixed.

Search budgets (deliberately modest — no exhaustive tuning): XGBoost
`n_iter=12`, Random Forest `n_iter=6`,
`cv_splits=3`.

## 2. Chronological validation strategy

Folds are built from contiguous *timestamp* blocks. For fold *i* the training
set is every timestamp up to block *i* and the validation set is block *i+1*;
therefore `max(train timestamps) < min(validation timestamps)` in every fold and
all road segments of a timestamp stay on one side of the split.

## 3. Baseline review (Phase 7 best model per task)

| Task | Best baseline | Metric | Value | Metric | Value |
|---|---|---|---|---|---|
| traffic_volume | xgboost | rmse | 54.7935 | r2 | 0.9612 |
| avg_speed | xgboost | rmse | 3.4364 | r2 | 0.9083 |
| congestion | xgboost | f1_macro | 0.7602 | accuracy | 0.8652 |

## 4. Hyperparameter search spaces

**XGBoost** (regression & classification):

| Hyper-parameter | Search distribution |
|---|---|
| n_estimators | randint[200, 500) |
| max_depth | randint[4, 9) |
| learning_rate | loguniform[0.03, 0.2] |
| subsample | uniform[0.6, 1] |
| colsample_bytree | uniform[0.6, 1] |
| min_child_weight | randint[1, 8) |
| reg_lambda | loguniform[0.01, 8] |
| reg_alpha | loguniform[0.001, 4] |
| gamma | loguniform[0.001, 4] |

**Random Forest** (regression & classification):

| Hyper-parameter | Search distribution |
|---|---|
| n_estimators | randint[100, 180) |
| max_depth | [None, 10, 14, 18] |
| min_samples_leaf | randint[2, 12) |
| min_samples_split | randint[2, 12) |
| max_features | ['sqrt', 0.3] |

## 5. Time split boundaries (unchanged from Phase 7)

| Split | Share | Timestamps | Rows | Start | End |
|---|---|---|---|---|---|
| Train | 70% | 5073 | 123716 | 2025-01-01 00:00:00 | 2025-04-16 16:00:00 |
| Validation | 15% | 1087 | 26482 | 2025-04-16 16:30:00 | 2025-05-09 07:30:00 |
| Test | 15% | 1088 | 26503 | 2025-05-09 08:00:00 | 2025-05-31 23:30:00 |

The test split is **held out** until the optimized model per task is fixed. The
Phase 8 split is produced by the exact same function as Phase 7, so the numbers
above match `reports/classical_ml_baseline_report.md`.

## 6. Optimization results per task

### 6.1 traffic_volume (regression -> `target_traffic_volume`)

**Family comparison on validation** (selection metric: `rmse`):

| Family | CV score | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|---|
| xgboost **(selected)** | -60.7635 | 38.5790 | 55.9729 | 0.9595 | 0.0930 |
| random_forest | -62.5553 | 39.0556 | 56.9101 | 0.9582 | 0.0945 |

**Selected family:** `xgboost`. **Best hyper-parameters:**

| Hyper-parameter | Value |
|---|---|
| colsample_bytree | 0.8447 |
| gamma | 0.0011 |
| learning_rate | 0.0313 |
| max_depth | 6 |
| min_child_weight | 3 |
| n_estimators | 369 |
| reg_alpha | 0.0015 |
| reg_lambda | 6.7127 |
| subsample | 0.6931 |

**Baseline vs optimized (validation):**

| Metric | Phase 7 baseline | Phase 8 optimized | Delta (opt - base) | Verdict |
|---|---|---|---|---|
| mae | 37.4698 | 38.5790 | 1.1092 | degraded |
| rmse | 54.7935 | 55.9729 | 1.1794 | degraded |
| r2 | 0.9612 | 0.9595 | -0.0017 | degraded |
| mape | 0.0893 | 0.0930 | 0.0037 | degraded |

**Test-set metrics for the optimized model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 39.1597 |
| RMSE | 57.2367 |
| R2 | 0.9607 |
| MAPE | 0.0927 |
| MAPE rows evaluated | 25,803 |
| MAPE zero rows excluded | 0 |

**Top 20 features (built-in importance):**

| Feature | Importance |
|---|---|
| traffic_volume_lag_1 | 0.4759 |
| is_peak_hour | 0.2326 |
| traffic_volume_lag_2 | 0.0402 |
| hour_cos | 0.0299 |
| occupancy_lag_1 | 0.0222 |
| hour | 0.0216 |
| road_capacity | 0.0154 |
| roadwork_flag | 0.0132 |
| is_weekend | 0.0117 |
| day_of_week | 0.0110 |
| avg_speed_lag_4 | 0.0107 |
| event_flag | 0.0105 |
| is_morning_peak | 0.0104 |
| hour_sin | 0.0093 |
| is_special_day | 0.0085 |
| traffic_volume_lag_3 | 0.0081 |
| weather_rain | 0.0075 |
| signal_timing | 0.0067 |
| public_holiday | 0.0057 |
| is_evening_peak | 0.0051 |

**Permutation importance — top 10 (validation split):**

| Feature | Permutation importance (validation) |
|---|---|
| traffic_volume_lag_1 | 185.6370 |
| hour_cos | 35.4219 |
| traffic_volume_lag_2 | 29.6889 |
| is_peak_hour | 25.9267 |
| road_capacity | 16.8619 |
| day_of_week | 13.6213 |
| hour | 10.7372 |
| hour_sin | 10.6724 |
| traffic_volume_lag_3 | 4.5311 |
| avg_speed_lag_1 | 3.8720 |

### 6.2 avg_speed (regression -> `target_avg_speed`)

**Family comparison on validation** (selection metric: `rmse`):

| Family | CV score | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|---|
| xgboost **(selected)** | -3.8312 | 2.6466 | 3.4308 | 0.9086 | 0.0831 |
| random_forest | -3.9286 | 2.7049 | 3.4998 | 0.9048 | 0.0842 |

**Selected family:** `xgboost`. **Best hyper-parameters:**

| Hyper-parameter | Value |
|---|---|
| colsample_bytree | 0.9262 |
| gamma | 0.3517 |
| learning_rate | 0.1196 |
| max_depth | 4 |
| min_child_weight | 3 |
| n_estimators | 460 |
| reg_alpha | 2.1707 |
| reg_lambda | 0.7765 |
| subsample | 0.9660 |

**Baseline vs optimized (validation):**

| Metric | Phase 7 baseline | Phase 8 optimized | Delta (opt - base) | Verdict |
|---|---|---|---|---|
| mae | 2.6479 | 2.6466 | -0.0013 | improved |
| rmse | 3.4364 | 3.4308 | -0.0056 | improved |
| r2 | 0.9083 | 0.9086 | 0.0003 | improved |
| mape | 0.0831 | 0.0831 | 0.0000 | degraded |

**Test-set metrics for the optimized model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 2.6427 |
| RMSE | 3.4406 |
| R2 | 0.9143 |
| MAPE | 0.0850 |
| MAPE rows evaluated | 25,817 |
| MAPE zero rows excluded | 0 |

**Top 20 features (built-in importance):**

| Feature | Importance |
|---|---|
| is_peak_hour | 0.7245 |
| is_weekend | 0.0972 |
| avg_speed_lag_1 | 0.0433 |
| day_of_week | 0.0197 |
| occupancy_lag_1 | 0.0161 |
| public_holiday | 0.0118 |
| event_flag | 0.0116 |
| avg_speed_lag_2 | 0.0103 |
| hour_cos | 0.0089 |
| hour | 0.0087 |
| signal_timing | 0.0084 |
| is_special_day | 0.0063 |
| roadwork_flag | 0.0058 |
| hour_sin | 0.0041 |
| visibility | 0.0032 |
| minute | 0.0028 |
| is_morning_peak | 0.0026 |
| occupancy_lag_2 | 0.0019 |
| is_evening_peak | 0.0016 |
| latitude | 0.0009 |

**Permutation importance — top 10 (validation split):**

| Feature | Permutation importance (validation) |
|---|---|
| is_peak_hour | 2.5730 |
| hour_cos | 1.7342 |
| hour_sin | 1.2778 |
| day_of_week | 1.2516 |
| avg_speed_lag_1 | 0.7847 |
| public_holiday | 0.5727 |
| hour | 0.4291 |
| avg_speed_lag_2 | 0.3610 |
| occupancy_lag_1 | 0.2768 |
| traffic_volume_lag_3 | 0.1683 |

### 6.3 congestion (classification -> `target_congestion_level`)

**Family comparison on validation** (selection metric: `f1_macro`):

| Family | CV score | Accuracy | F1(macro) | F1(weighted) |
|---|---|---|---|---|
| xgboost **(selected)** | 0.7366 | 0.8621 | 0.7579 | 0.8663 |
| random_forest | 0.7315 | 0.8544 | 0.7550 | 0.8595 |

**Selected family:** `xgboost`. **Best hyper-parameters:**

| Hyper-parameter | Value |
|---|---|
| colsample_bytree | 0.9400 |
| gamma | 0.0416 |
| learning_rate | 0.0360 |
| max_depth | 8 |
| min_child_weight | 3 |
| n_estimators | 371 |
| reg_alpha | 0.1979 |
| reg_lambda | 3.7641 |
| subsample | 0.7889 |

**Baseline vs optimized (validation):**

| Metric | Phase 7 baseline | Phase 8 optimized | Delta (opt - base) | Verdict |
|---|---|---|---|---|
| accuracy | 0.8652 | 0.8621 | -0.0031 | degraded |
| precision_macro | 0.7448 | 0.7417 | -0.0031 | degraded |
| recall_macro | 0.7781 | 0.7771 | -0.0010 | degraded |
| f1_macro | 0.7602 | 0.7579 | -0.0023 | degraded |
| f1_weighted | 0.8691 | 0.8663 | -0.0028 | degraded |

**Test-set metrics for the optimized model** (test previously held out):

| Metric | Value |
|---|---|
| Accuracy | 0.8664 |
| Precision (macro) | 0.7512 |
| Recall (macro) | 0.7821 |
| F1 (macro) | 0.7653 |
| F1 (weighted) | 0.8705 |

**Confusion matrix (rows = actual, cols = predicted)** — order ['Free-flow', 'Moderate', 'Heavy', 'Severe']:

```
[[12480  1031     0     0]
 [  187  4620   600    20]
 [    0   261  1456   490]
 [    0     2   415   944]]
```

**Classification report (test):**

```
              precision    recall  f1-score   support

   Free-flow     0.9852    0.9237    0.9535     13511
    Moderate     0.7812    0.8513    0.8147      5427
       Heavy     0.5892    0.6597    0.6225      2207
      Severe     0.6492    0.6936    0.6707      1361

    accuracy                         0.8664     22506
   macro avg     0.7512    0.7821    0.7653     22506
weighted avg     0.8769    0.8664    0.8705     22506

```

**Top 20 features (built-in importance):**

| Feature | Importance |
|---|---|
| is_peak_hour | 0.2973 |
| occupancy_lag_1 | 0.1251 |
| is_weekend | 0.0516 |
| avg_speed_lag_1 | 0.0483 |
| is_special_day | 0.0417 |
| roadwork_flag | 0.0410 |
| day_of_week | 0.0340 |
| hour_cos | 0.0326 |
| hour_sin | 0.0318 |
| event_flag | 0.0299 |
| public_holiday | 0.0282 |
| hour | 0.0258 |
| is_morning_peak | 0.0240 |
| is_evening_peak | 0.0148 |
| signal_timing | 0.0106 |
| rainfall | 0.0105 |
| occupancy_lag_2 | 0.0084 |
| minute | 0.0083 |
| weather_clear | 0.0082 |
| traffic_volume_lag_1 | 0.0082 |

**Permutation importance — top 10 (validation split):**

| Feature | Permutation importance (validation) |
|---|---|
| is_peak_hour | 0.1446 |
| day_of_week | 0.0894 |
| hour_cos | 0.0750 |
| occupancy_lag_1 | 0.0507 |
| hour_sin | 0.0375 |
| hour | 0.0251 |
| avg_speed_lag_1 | 0.0210 |
| latitude | 0.0108 |
| traffic_volume_lag_1 | 0.0098 |
| occupancy_lag_2 | 0.0090 |


## 7. Congestion-class analysis

Per-class test-set precision / recall / F1 (Phase 7 baseline → Phase 8 optimized):

| Class | Test support | P (base) | P (opt) | R (base) | R (opt) | F1 (base) | F1 (opt) |
|---|---|---|---|---|---|---|---|
| Free-flow | 13511 | 0.9833 | 0.9852 | 0.9264 | 0.9237 | 0.9540 | 0.9535 |
| Moderate | 5427 | 0.7807 | 0.7812 | 0.8496 | 0.8513 | 0.8137 | 0.8147 |
| Heavy | 2207 | 0.5900 | 0.5892 | 0.6597 | 0.6597 | 0.6229 | 0.6225 |
| Severe | 1361 | 0.6648 | 0.6492 | 0.6848 | 0.6936 | 0.6746 | 0.6707 |

The rare, adjacent severity classes are the hard cases; the off-diagonal mass is
concentrated between neighbouring levels:

- Actual **Heavy** predicted Severe: 490; Actual **Severe** predicted Heavy: 415
- Actual Moderate predicted Heavy: 600; Actual Heavy predicted Moderate: 261

The class distribution and split membership are identical to Phase 7 (same
chronological split). Imbalance is handled with class/sample weights applied
**inside** the estimator, so no row is duplicated and no oversampling crosses a
timestamp boundary. Unlabelled congestion rows are excluded, never imputed.

## 8. Limitations & observations

1. **Diminishing returns on volume/speed.** Recent-history lags already explain
   most variance, so tuning yields modest gains; large jumps would be suspicious.
2. **Congestion is the hard task.** Rare Heavy/Severe classes and the ordinal
   adjacency of the scale keep macro-F1 well below accuracy.
3. **Controlled, not exhaustive search.** `RandomizedSearchCV` explores a small
   random subset of a bounded space; a wider search could move results slightly.
4. **No oversampling across time.** Imbalance is handled with class/sample
   weights only — no row duplication and no resampling that would cross a
   timestamp boundary.
5. **Permutation importance is sampled** from the validation split (capped rows)
   for runtime; it is used for interpretation, never for test-time selection.
6. **Seasonal coverage** remains Jan–May only.

## 9. Recommended models for Phase 9

| Task | Recommended model | Optimized kept? | Primary metric | Validation value |
|---|---|---|---|---|
| traffic_volume | xgboost (Phase 8) | no - baseline retained | rmse | 55.9729 |
| avg_speed | xgboost (Phase 8) | yes | rmse | 3.4308 |
| congestion | xgboost (Phase 8) | no - baseline retained | f1_macro | 0.7579 |
