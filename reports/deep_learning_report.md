# FlowCast — Phase 10: Deep-Learning Sequence Models (LSTM & GRU)

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 10 — Deep Learning (LSTM vs GRU)
**Input dataset:** `data/processed/flowcast_features.csv`
**Module:** `src/dl_model.py`
**Metrics module:** `src/evaluate.py`
**Device:** CPU (PyTorch 2.16.0+cpu)

> All metrics are computed from the actual engineered dataset after training.
> No number is estimated or fabricated. The Phase 5 dataset is opened read-only
> and is never modified. Preprocessing statistics are fitted on the training
> split only. No dashboard and no dataset modification are involved.

---

## 1. Objective & method

1. Build **sequence windows** of the last 12 30-minute
   feature vectors per road segment (360
   minutes of context).
2. Train **LSTM** and **GRU** regressors for traffic volume and average speed.
3. Use **validation only** for early stopping and architecture selection.
4. Evaluate the selected model once on the untouched chronological test split.
5. Save weights, preprocessing objects, training histories and loss curves.

## 2. Sequence construction (chronological, gap-aware, leak-free)

Each sample is ``X = [f_(t-11) ... f_t]`` (feature
vectors known at or before ``t``) with label ``y = target_t``. Windows are built
per road and per split from **contiguous** 30-minute steps only, so a window
never spans a sensor gap, a road boundary or a train/validation/test boundary.

| Split | Share | Timestamps | Rows | Windows (volume) | Windows (speed) | Start | End |
|---|---|---|---|---|---|---|---|
| Train | 70% | 5073 | 123716 | 91,464 | 91,451 | 2025-01-01 00:00:00 | 2025-04-16 16:00:00 |
| Validation | 15% | 1087 | 26482 | 19,202 | 19,206 | 2025-04-16 16:30:00 | 2025-05-09 07:30:00 |
| Test | 15% | 1088 | 26503 | 19,152 | 19,163 | 2025-05-09 08:00:00 | 2025-05-31 23:30:00 |

* Sequence length: **12** steps (360 min)
* Step: **30** minutes
* Input features: **48** (`features.FEATURE_COLUMNS`)
* Candidate windows needing a non-contiguous step or a missing target are
  excluded, so every window is a dense, gap-free 30-minute sequence.
* Feature/target overlap: **none** (asserted empty)

## 3. Preprocessing (training-only)

A **median imputation + standardisation** step (`FeatureScaler`) and a target
standardiser (`TargetScaler`) are fitted on the **training windows only** and
applied unchanged to validation/test and at inference. Imputation handles lag
NaNs at sequence starts; it is never fitted on validation or test data.

## 4. Architectures & training configuration

Both architectures are a single-output recurrent regressor: the last hidden
state of the recurrent stack feeds a linear head. Early stopping monitors
validation loss; `ReduceLROnPlateau` decays the learning rate on a plateau.

| Setting | Value |
|---|---|
| Hidden size | 64 |
| Recurrent layers | 1 |
| Dropout | 0.0 |
| Learning rate | 0.001 |
| Weight decay | 0.0 |
| Batch size | 512 |
| Max epochs | 35 |
| Early-stopping patience | 6 |
| LR schedule | ReduceLROnPlateau(factor=0.5, patience=2) |
| Gradient clipping | 1.0 |
| Seed | 42 |

## 5. Results

### 5.1 traffic_volume (`target_traffic_volume`)

Validation metrics (used for architecture selection; early-stopping checkpoint):

| Architecture | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| lstm | 36.2699 | 52.9011 | 0.9636 | 0.0885 |
| gru **(selected)** | 36.1829 | 52.4999 | 0.9641 | 0.0890 |

**Selected architecture:** `gru` (lowest validation RMSE, epoch
24).

**Test-set metrics for the selected model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 37.1371 |
| RMSE | 54.1376 |
| R2 | 0.9649 |
| MAPE | 0.0899 |
| MAPE rows evaluated | 19,152 |
| MAPE zero rows excluded | 0 |
| Test windows | 19,152 |

**All architectures - test metrics (reference only; not used for selection):**

| Architecture | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| lstm | 37.3243 | 54.5007 | 0.9644 | 0.0899 |
| gru **(selected)** | 37.1371 | 54.1376 | 0.9649 | 0.0899 |

### 5.2 avg_speed (`target_avg_speed`)

Validation metrics (used for architecture selection; early-stopping checkpoint):

| Architecture | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| lstm | 2.6478 | 3.4234 | 0.9087 | 0.0824 |
| gru **(selected)** | 2.6379 | 3.4064 | 0.9096 | 0.0818 |

**Selected architecture:** `gru` (lowest validation RMSE, epoch
22).

**Test-set metrics for the selected model** (test previously held out):

| Metric | Value |
|---|---|
| MAE | 2.6234 |
| RMSE | 3.4113 |
| R2 | 0.9151 |
| MAPE | 0.0824 |
| MAPE rows evaluated | 19,163 |
| MAPE zero rows excluded | 0 |
| Test windows | 19,163 |

**All architectures - test metrics (reference only; not used for selection):**

| Architecture | MAE | RMSE | R2 | MAPE |
|---|---|---|---|---|
| lstm | 2.6342 | 3.4252 | 0.9145 | 0.0830 |
| gru **(selected)** | 2.6234 | 3.4113 | 0.9151 | 0.0824 |

## 6. Visualizations

- `traffic_volume_lstm_loss.png` — traffic_volume — LSTM loss curves
- `traffic_volume_gru_loss.png` — traffic_volume — GRU loss curves
- `traffic_volume_predicted_vs_actual.png` — traffic_volume — predicted vs actual (selected model, test)
- `traffic_volume_residuals.png` — traffic_volume — residuals (selected model, test)
- `avg_speed_lstm_loss.png` — avg_speed — LSTM loss curves
- `avg_speed_gru_loss.png` — avg_speed — GRU loss curves
- `avg_speed_predicted_vs_actual.png` — avg_speed — predicted vs actual (selected model, test)
- `avg_speed_residuals.png` — avg_speed — residuals (selected model, test)

## 7. Saved artifacts

Weights (`.pt`), preprocessing objects (`*_preprocess.joblib`) and training
histories (`*_history.json`) are saved under `models/deep_learning/<task>/`:

| Task | Architecture | Weights file |
|---|---|---|
| traffic_volume | lstm | lstm.pt |
| traffic_volume | gru | gru.pt |
| avg_speed | lstm | lstm.pt |
| avg_speed | gru | gru.pt |

A `models/deep_learning/manifest.json` records the configuration, sequence
statistics and per-architecture validation/test metrics.

## 8. Leakage safeguards

1. **Feature contract** — only `features.FEATURE_COLUMNS` are inputs; the 12
   target columns (current + future) are excluded and the overlap is asserted
   empty.
2. **Gap-aware windows** — a window's rows are exactly consecutive 30-minute
   steps within one road and one split.
3. **Training-only preprocessing** — scaler/imputer statistics come from the
   training split; the test split is never seen during fitting or selection.
4. **Selection on validation** — the test split is evaluated once, after the
   architecture is chosen.

## 9. Limitations & observations

1. **Regression scope only.** Phase 10 models volume and speed; the congestion
   classifier remains classical.
2. **Present-window target.** Like the classical models, these predict the
   target *at* the window end; the 30/60/90/120-minute future targets are part
   of the prediction-engine work.
3. **CPU-only, modest budget.** Fixed, documented hyper-parameters with early
   stopping (not an exhaustive hyper-parameter search) keep the run tractable.
4. **Seasonal coverage** is Jan–May only.
5. **Phase 11 benchmark** compares these models against XGBoost/Random Forest on
   the identical chronological test split before any "DL is better" claim.

## 10. Recommended models for Phase 11

- **Traffic volume:** `gru`
- **Average speed:** `gru`
