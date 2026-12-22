# FlowCast — Phase 9: Final Classical ML Evaluation Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 9 — Final Classical ML Evaluation
**Input dataset:** `data/processed/flowcast_features.csv`
**Baseline (Phase 7):** `models/classical/`
**Optimized (Phase 8):** `models/optimized/`
**Evaluation module:** `src/final_eval.py`
**Metrics module:** `src/evaluate.py`

> All metrics are computed from the actual engineered dataset by re-scoring the
> saved candidate pipelines. No number is estimated or fabricated. Phase 7 and
> Phase 8 artifacts are loaded read-only and are **never modified**. No deep
> learning, no dashboard, no random train/test splitting and no test-data model
> selection are used.

---

## 1. Objective & method

1. **Review Phase 7 baselines** — the four saved baseline pipelines per task.
2. **Review Phase 8 optimized models** — the two saved optimized families per task.
3. **Compare all candidates** on the *same* validation split, using the same
   metric code as Phases 7/8.
4. **Select the best model per task by validation only.**
5. **Evaluate the selected models on the untouched chronological test split.**
6. Generate evaluation visualizations and save the final classical models.

## 2. Dataset & chronological split (unchanged from Phases 7–8)

| Split | Share | Timestamps | Rows | Start | End |
|---|---|---|---|---|---|
| Train | 70% | 5073 | 123716 | 2025-01-01 00:00:00 | 2025-04-16 16:00:00 |
| Validation | 15% | 1087 | 26482 | 2025-04-16 16:30:00 | 2025-05-09 07:30:00 |
| Test | 15% | 1088 | 26503 | 2025-05-09 08:00:00 | 2025-05-31 23:30:00 |

The split is strictly chronological and by *timestamp* (every road segment at an
instant stays in one split), produced by the same `src.ml_models.time_split`
function as Phases 7 and 8, so boundaries are identical.

## 3. Candidate models

| Task | Candidate | Phase | File |
|---|---|---|---|
| traffic_volume | P7 dummy_regressor | Phase 7 | dummy_regressor.joblib |
| traffic_volume | P7 linear_regression | Phase 7 | linear_regression.joblib |
| traffic_volume | P7 random_forest | Phase 7 | random_forest.joblib |
| traffic_volume | P7 xgboost | Phase 7 | xgboost.joblib |
| traffic_volume | P8 xgboost | Phase 8 | xgboost.joblib |
| traffic_volume | P8 random_forest | Phase 8 | random_forest.joblib |
| avg_speed | P7 dummy_regressor | Phase 7 | dummy_regressor.joblib |
| avg_speed | P7 linear_regression | Phase 7 | linear_regression.joblib |
| avg_speed | P7 random_forest | Phase 7 | random_forest.joblib |
| avg_speed | P7 xgboost | Phase 7 | xgboost.joblib |
| avg_speed | P8 xgboost | Phase 8 | xgboost.joblib |
| avg_speed | P8 random_forest | Phase 8 | random_forest.joblib |
| congestion | P7 dummy_classifier | Phase 7 | dummy_classifier.joblib |
| congestion | P7 logistic_regression | Phase 7 | logistic_regression.joblib |
| congestion | P7 random_forest | Phase 7 | random_forest.joblib |
| congestion | P7 xgboost | Phase 7 | xgboost.joblib |
| congestion | P8 xgboost | Phase 8 | xgboost.joblib |
| congestion | P8 random_forest | Phase 8 | random_forest.joblib |

Phase 8's `optimized.joblib` is the family already selected during optimization
(`xgboost` for all three tasks), so the two optimized families are used directly
to avoid a duplicate row.

## 4. Selection rule

The best model per task is chosen by the **validation** primary metric:
`rmse` (lower is better) for the regression tasks and `f1_macro` (higher is
better) for congestion. The test split is not consulted during selection.

## 5. Per-task results

### 5.1 traffic_volume (regression -> `target_traffic_volume`)

Selection metric: `rmse` (validation). Candidates re-scored on the shared
validation split:

| Candidate | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| P7 dummy_regressor | 227.7160 | 278.3018 | -0.0003 | 0.8148 |
| P7 linear_regression | 55.7616 | 77.9494 | 0.9215 | 0.1516 |
| P7 random_forest | 40.5509 | 59.4188 | 0.9544 | 0.0973 |
| P7 xgboost **(selected)** | 37.4698 | 54.7935 | 0.9612 | 0.0893 |
| P8 xgboost | 37.7240 | 54.9738 | 0.9610 | 0.0906 |
| P8 random_forest | 39.0556 | 56.9101 | 0.9582 | 0.0945 |

**Selected model:** `P7 xgboost` (Phase 7).

**Final test-set metrics (test previously held out):**

| Metric | Value |
|---|---|
| MAE | 38.0829 |
| RMSE | 56.0781 |
| R2 | 0.9623 |
| MAPE | 0.0889 |
| MAPE rows evaluated | 25,803 |
| MAPE zero rows excluded | 0 |
| Test rows | 25,803 |

**All candidates — test metrics (reference only; not used for selection):**

| Candidate | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| P7 dummy_regressor | 233.0632 | 289.0188 | -0.0020 | 0.8317 |
| P7 linear_regression | 58.1385 | 81.4159 | 0.9205 | 0.1637 |
| P7 random_forest | 41.7381 | 61.5429 | 0.9546 | 0.0983 |
| P7 xgboost **(selected)** | 38.0829 | 56.0781 | 0.9623 | 0.0889 |
| P8 xgboost | 38.3941 | 56.2412 | 0.9621 | 0.0905 |
| P8 random_forest | 39.8820 | 58.6483 | 0.9587 | 0.0942 |

### 5.2 avg_speed (regression -> `target_avg_speed`)

Selection metric: `rmse` (validation). Candidates re-scored on the shared
validation split:

| Candidate | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| P7 dummy_regressor | 9.2685 | 11.3715 | -0.0046 | 0.3158 |
| P7 linear_regression | 3.3364 | 4.4233 | 0.8480 | 0.1100 |
| P7 random_forest | 2.7022 | 3.5096 | 0.9043 | 0.0840 |
| P7 xgboost | 2.6479 | 3.4364 | 0.9083 | 0.0831 |
| P8 xgboost **(selected)** | 2.6466 | 3.4308 | 0.9086 | 0.0831 |
| P8 random_forest | 2.7049 | 3.4998 | 0.9048 | 0.0842 |

**Selected model:** `P8 xgboost` (Phase 8).

**Final test-set metrics (test previously held out):**

| Metric | Value |
|---|---|
| MAE | 2.6427 |
| RMSE | 3.4406 |
| R2 | 0.9143 |
| MAPE | 0.0850 |
| MAPE rows evaluated | 25,817 |
| MAPE zero rows excluded | 0 |
| Test rows | 25,817 |

**All candidates — test metrics (reference only; not used for selection):**

| Candidate | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| P7 dummy_regressor | 9.4908 | 11.7616 | -0.0010 | 0.3472 |
| P7 linear_regression | 3.3889 | 4.4936 | 0.8539 | 0.1157 |
| P7 random_forest | 2.6847 | 3.5044 | 0.9111 | 0.0857 |
| P7 xgboost | 2.6636 | 3.4674 | 0.9130 | 0.0859 |
| P8 xgboost **(selected)** | 2.6427 | 3.4406 | 0.9143 | 0.0850 |
| P8 random_forest | 2.6770 | 3.4850 | 0.9121 | 0.0855 |

### 5.3 congestion (classification -> `target_congestion_level`)

Selection metric: `f1_macro` (validation). Candidates re-scored on the shared
validation split:

| Candidate | Accuracy | P(macro) | R(macro) | F1(macro) | F1(weighted) |
|---|---|---|---|---|---|
| P7 dummy_classifier | 0.6074 | 0.1518 | 0.2500 | 0.1889 | 0.4590 |
| P7 logistic_regression | 0.8222 | 0.6853 | 0.7280 | 0.7040 | 0.8292 |
| P7 random_forest | 0.8446 | 0.7234 | 0.7773 | 0.7469 | 0.8510 |
| P7 xgboost **(selected)** | 0.8652 | 0.7448 | 0.7781 | 0.7602 | 0.8691 |
| P8 xgboost | 0.8621 | 0.7417 | 0.7771 | 0.7579 | 0.8663 |
| P8 random_forest | 0.8544 | 0.7325 | 0.7838 | 0.7550 | 0.8595 |

**Selected model:** `P7 xgboost` (Phase 7).

**Final test-set metrics (test previously held out):**

| Metric | Value |
|---|---|
| Accuracy | 0.8671 |
| Precision (macro) | 0.7547 |
| Recall (macro) | 0.7801 |
| F1 (macro) | 0.7663 |
| F1 (weighted) | 0.8708 |
| Test rows | 22,506 |

**Confusion matrix (test; rows = actual, cols = predicted)** — order ['Free-flow', 'Moderate', 'Heavy', 'Severe']:

```
[[12517   994     0     0]
 [  213  4611   584    19]
 [    0   300  1456   451]
 [    0     1   428   932]]
```

**Classification report (test):**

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

**All candidates — test metrics (reference only; not used for selection):**

| Candidate | Accuracy | F1(macro) | F1(weighted) |
|---|---|---|---|
| P7 dummy_classifier | 0.6003 | 0.1876 | 0.4504 |
| P7 logistic_regression | 0.8256 | 0.7170 | 0.8325 |
| P7 random_forest | 0.8485 | 0.7526 | 0.8544 |
| P7 xgboost **(selected)** | 0.8671 | 0.7663 | 0.8708 |
| P8 xgboost | 0.8664 | 0.7653 | 0.8705 |
| P8 random_forest | 0.8589 | 0.7631 | 0.8635 |

## 6. Final model per task

| Task | Selected | Metric | Val | Test |
|---|---|---|---|---|
| traffic_volume | P7 xgboost | rmse | 54.7935 | 56.0781 |
| avg_speed | P8 xgboost | rmse | 3.4308 | 3.4406 |
| congestion | P7 xgboost | f1_macro | 0.7602 | 0.7663 |

The congestion winner is `P7 xgboost` (test macro-F1
0.7663, accuracy 0.8671).

## 7. Visualizations

- `traffic_volume_model_comparison.png` — traffic_volume_comparison
- `traffic_volume_predicted_vs_actual.png` — traffic_volume_pred_vs_actual
- `traffic_volume_residuals.png` — traffic_volume_residuals
- `avg_speed_model_comparison.png` — avg_speed_comparison
- `avg_speed_predicted_vs_actual.png` — avg_speed_pred_vs_actual
- `avg_speed_residuals.png` — avg_speed_residuals
- `congestion_model_comparison.png` — congestion_comparison
- `congestion_confusion_matrix.png` — congestion_confusion

## 8. Saved artifacts

The selected classical pipeline per task is saved under `models/final/classical/`:

| Task | Selected | Path |
|---|---|---|
| traffic_volume | P7 xgboost | C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\final\classical\traffic_volume\selected.joblib |
| avg_speed | P8 xgboost | C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\final\classical\avg_speed\selected.joblib |
| congestion | P7 xgboost | C:\Users\adith\Desktop\AI-Powered Smart Traffic Flow Prediction Platform\models\final\classical\congestion\selected.joblib |

A `models/final/classical/manifest.json` records the selection metric, the chosen
model per task and its validation/test metrics. Phase 7 and Phase 8 artifacts are
left untouched.

## 9. Limitations & observations

1. **Validation-selected, test-reported.** Selection uses validation only; test
   metrics are reported for transparency and are not used to choose a model.
2. **Classical ceiling.** Recent-history lags dominate; tuning gives small gains
   over the Phase 7 baselines (see the Phase 8 report for the exact deltas).
3. **Congestion remains the hardest task** — rare Heavy/Severe classes and the
   ordinal adjacency of the scale keep macro-F1 well below accuracy.
4. **Horizon-agnostic.** These models predict the current-window target; the
   30/60/90/120-minute future targets are reserved for the prediction engine.
5. **Seasonal coverage** is Jan–May only.

## 10. Recommended models for Phase 10/11

- **Traffic volume:** `P7 xgboost`
- **Average speed:** `P8 xgboost`
- **Congestion:** `P7 xgboost`

These are persisted in `models/final/classical/` and are the classical
references that Phase 10 (deep learning) and Phase 11 (benchmarking) must beat
or match, evaluated on the same chronological test split.
