# FlowCast — Phase 7: Classical ML Baseline Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 7 — Classical Machine Learning Baseline Models
**Input dataset:** `data/processed/flowcast_features.csv`
**Training module:** `src/ml_models.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset. No number is
> estimated or fabricated. The input dataset is opened read-only and is never
> modified. No deep-learning model, dashboard or hyper-parameter search is used.

---

## 1. Dataset preparation

| Property | Value |
|----------|------:|
| Records loaded | 176,701 |
| Input features | 48 |
| Distinct timestamps | 7,248 |
| Cross-validation | none (chronological hold-out) |
| Split fractions | [0.7, 0.15, 0.15] |

Feature matrices contain only the leak-free feature contract columns. Missing
feature values are handled by a **median `SimpleImputer` fitted on the training
split only** (it lives inside each model's `Pipeline`, so it never sees
validation or test data). Rows whose *target* is missing are dropped for that
task only — never imputed.

Per-task usable rows (target present):

| Task | Labelled rows | Train | Val | Test |
|---|---|---|---|---|
| traffic_volume | 172114 | 120523 | 25788 | 25803 |
| avg_speed | 172122 | 120512 | 25793 | 25817 |
| congestion | 150077 | 105064 | 22507 | 22506 |

## 2. Feature selection

* **Used as inputs (48):** time/cyclical encodings, lag features
  (`*_lag_1..4`), shifted rolling means, weather variables + one-hot flags,
  calendar flags and static segment attributes.
* **Excluded (target or leakage):** all 12 target columns plus raw identifiers
  and present-window measurements (see `src/features.py`).
* **Feature/target overlap:** none (asserted empty).

Selected excluded columns (non-exhaustive):

| Column | Reason |
|---|---|
| road_id | identifier (categorical key, not a numeric feature) |
| road_name | identifier / free text |
| date | raw date string (superseded by time features + timestamp) |
| time | raw time string (superseded by time features) |
| timestamp | chronological key, not a feature |
| weather_hour | join key from Phase 4 |
| station_id | duplicate of weather_station_id (join evidence) |
| weather_station_id | identifier |
| weather_condition | raw category (one-hot encoded into weather_*) |
| weather_condition_raw | pre-standardisation category (audit only) |
| vehicle_type_dist | raw JSON string (non-numeric) |
| veh_2W | present-window composition (time-varying reading, not history) |

## 3. Time split boundaries

| Split | Share | Timestamps | Rows | Start | End |
|---|---|---|---|---|---|
| Train | 70% | 5073 | 123716 | 2025-01-01 00:00:00 | 2025-04-16 16:00:00 |
| Validation | 15% | 1087 | 26482 | 2025-04-16 16:30:00 | 2025-05-09 07:30:00 |
| Test | 15% | 1088 | 26503 | 2025-05-09 08:00:00 | 2025-05-31 23:30:00 |

The split is **strictly chronological and by timestamp**: every road segment at a
given timestamp falls in the same split, so no future observation is used to
predict the past. The test split is **held out** until the best validation model
per task is chosen.

## 4. Models trained & evaluation

Fixed, non-tuned baseline hyper-parameters are used (documented in
`src/ml_models.py`). Class imbalance is handled with `class_weight="balanced"`
for Logistic Regression / Random Forest and balanced sample weights for XGBoost.

### 4.1 traffic_volume (regression -> `target_traffic_volume`)

Validation metrics (used for model comparison):

| Model | n | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|---|
| dummy_regressor | 25788 | 227.7160 | 278.3018 | -0.0003 | 0.8148 |
| linear_regression | 25788 | 55.7616 | 77.9494 | 0.9215 | 0.1516 |
| random_forest | 25788 | 40.5509 | 59.4188 | 0.9544 | 0.0973 |
| xgboost **(best)** | 25788 | 37.4698 | 54.7935 | 0.9612 | 0.0893 |

**Selected model:** `xgboost` (lowest validation RMSE).

**Test-set metrics for the selected model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 38.0829 |
| RMSE | 56.0781 |
| R2 | 0.9623 |
| MAPE | 0.0889 |
| MAPE rows evaluated | 25,803 |
| MAPE zero rows excluded | 0 |

### 4.2 avg_speed (regression -> `target_avg_speed`)

Validation metrics (used for model comparison):

| Model | n | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|---|
| dummy_regressor | 25793 | 9.2685 | 11.3715 | -0.0046 | 0.3158 |
| linear_regression | 25793 | 3.3364 | 4.4233 | 0.8480 | 0.1100 |
| random_forest | 25793 | 2.7022 | 3.5096 | 0.9043 | 0.0840 |
| xgboost **(best)** | 25793 | 2.6479 | 3.4364 | 0.9083 | 0.0831 |

**Selected model:** `xgboost` (lowest validation RMSE).

**Test-set metrics for the selected model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 2.6636 |
| RMSE | 3.4674 |
| R2 | 0.9130 |
| MAPE | 0.0859 |
| MAPE rows evaluated | 25,817 |
| MAPE zero rows excluded | 0 |


### 4.3 congestion (classification -> `target_congestion_level`)

Validation metrics (labelled rows only; integer-encoded classes):

| Model | n | Accuracy | Precision(macro) | Recall(macro) | F1(macro) | F1(weighted) |
|---|---|---|---|---|---|---|
| dummy_classifier | 22507 | 0.6074 | 0.1518 | 0.2500 | 0.1889 | 0.4590 |
| logistic_regression | 22507 | 0.8222 | 0.6853 | 0.7280 | 0.7040 | 0.8292 |
| random_forest | 22507 | 0.8446 | 0.7234 | 0.7773 | 0.7469 | 0.8510 |
| xgboost **(best)** | 22507 | 0.8652 | 0.7448 | 0.7781 | 0.7602 | 0.8691 |

**Selected model:** `xgboost` (highest validation macro F1).

**Test-set metrics for the selected model** (test previously held out):

| Metric | Value |
|---|---|
| Accuracy | 0.8671 |
| Precision (macro) | 0.7547 |
| Recall (macro) | 0.7801 |
| F1 (macro) | 0.7663 |
| F1 (weighted) | 0.8708 |

**Confusion matrix (rows = actual, cols = predicted)** — order ['Free-flow', 'Moderate', 'Heavy', 'Severe']:

```
[[12517   994     0     0]
 [  213  4611   584    19]
 [    0   300  1456   451]
 [    0     1   428   932]]
```

**Classification report:**

```
              precision    recall  f1-score   support

   Free-flow     0.9833    0.9264    0.9540     13511
    Moderate     0.7807    0.8496    0.8137      5427
       Heavy     0.5900    0.6597    0.6229      2207
      Severe     0.6648    0.6848    0.6746      1361

    accuracy                         0.8671     22506
   macro avg     0.7547    0.7801    0.7663     22506
weighted avg     0.8766    0.8671    0.8708     22506

```


## 5. Model comparison — best validation model per task

| Task | Selected model | Primary metric | Validation value |
|---|---|---|---|
| traffic_volume | xgboost | rmse | 54.7935 |
| avg_speed | xgboost | rmse | 3.4364 |
| congestion | xgboost | f1_macro | 0.7602 |

## 6. Saved artifacts

Every trained baseline pipeline (preprocessing + estimator) is saved with
`joblib` under `models/classical/<task>/`:

- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\traffic_volume\dummy_regressor.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\traffic_volume\linear_regression.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\traffic_volume\random_forest.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\traffic_volume\xgboost.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\avg_speed\dummy_regressor.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\avg_speed\linear_regression.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\avg_speed\random_forest.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\avg_speed\xgboost.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\congestion\dummy_classifier.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\congestion\logistic_regression.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\congestion\random_forest.joblib`
- `C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\classical\congestion\xgboost.joblib`

A `models/classical/manifest.json` records the split boundaries, feature list,
selected models and their validation metrics.

## 7. Limitations & observations

1. **Autocorrelation dominates.** Volume/speed are highly predictable from their
   own recent history; simple lag features already make the linear model strong,
   so the baselines are a demanding reference for later models.
2. **Horizon-agnostic.** These baselines predict the *current* window target.
   The 30/60/90/120-minute future targets are reserved for later phases.
3. **Congestion imbalance.** The 4-class target is imbalanced
   (Free-flow dominates); macro F1 is therefore the selection metric and
   naive accuracy is misleading.
4. **Unlabelled congestion rows are excluded**, never imputed.
5. **No deep learning / no tuning** by design — performance reflects a
   deliberately simple baseline, not an optimised ceiling.
6. **Seasonal coverage** is Jan–May only, so the model has not seen a full
   annual cycle.
