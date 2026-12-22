# FlowCast — Phase 6 Exploratory Data Analysis Report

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
| Records | 176,701 |
| Columns | 96 |
| Road segments | 25 |
| Duplicate rows | 0 |
| Duplicate `(road_id, timestamp)` | 0 |
| Missing cells (total) | 798,565 (4.70%) |
| Time range | 2025-01-01 00:00:00 → 2025-05-31 23:30:00 |

Columns with missing values (all are structural warm-up of lag/rolling features
or targets, inherited sensor gaps — nothing is imputed):

| Column | Missing cells |
|---|---|
| holiday_name | 169,690 |
| event_name | 169,663 |
| traffic_volume_rolling_mean_12 | 81,816 |
| traffic_volume_rolling_mean_6 | 47,063 |
| congestion_level | 26,624 |
| target_congestion_level | 26,624 |
| traffic_volume_rolling_mean_3 | 25,351 |
| avg_speed_rolling_mean_3 | 25,321 |
| occupancy_rolling_mean_3 | 25,315 |
| traffic_volume_lag_4 | 8,958 |
| target_traffic_volume_120min | 8,956 |
| target_avg_speed_120min | 8,951 |
| avg_speed_lag_4 | 8,947 |
| occupancy_lag_4 | 8,945 |
| traffic_volume_lag_3 | 8,925 |
| avg_speed_lag_3 | 8,919 |
| occupancy_lag_3 | 8,911 |
| target_traffic_volume_60min | 8,908 |
| target_traffic_volume_90min | 8,902 |
| target_avg_speed_60min | 8,900 |
| target_traffic_volume_30min | 8,894 |
| traffic_volume_lag_2 | 8,893 |
| target_avg_speed_30min | 8,890 |
| target_avg_speed_90min | 8,890 |
| traffic_volume_lag_1 | 8,889 |
| avg_speed_lag_2 | 8,882 |
| avg_speed_lag_1 | 8,880 |
| occupancy_lag_2 | 8,879 |
| occupancy_lag_1 | 8,874 |
| traffic_volume | 4,587 |
| target_traffic_volume | 4,587 |
| avg_speed | 4,579 |
| target_avg_speed | 4,579 |
| occupancy | 4,573 |

**Numerical distributions** (NaNs excluded):

| Column | Count | Mean | Std | Min | Median | Max | Skew |
|---|---|---|---|---|---|---|---|
| traffic_volume | 172114 | 431.29 | 283.407 | 41.0 | 362.0 | 2090.0 | 1.003 |
| avg_speed | 172122 | 42.11 | 11.393 | 6.7 | 44.9 | 64.8 | -1.012 |
| occupancy | 172128 | 31.163 | 19.618 | 3.0 | 27.0 | 100.0 | 0.839 |
| temperature | 176701 | 17.975 | 4.371 | 5.8 | 18.0 | 29.8 | -0.002 |
| rainfall | 176701 | 0.192 | 1.059 | 0.0 | 0.0 | 8.9 | 6.016 |
| visibility | 176701 | 9673.154 | 1499.096 | 301.0 | 10000.0 | 10000.0 | -4.548 |

The traffic variables have markedly non-normal shapes: `traffic_volume` is
**right-skewed** (skew 1.003) while `avg_speed` is **left-skewed**
(skew -1.012) — a shape typical of traffic flow, with a long tail of
high-volume / low-speed congested windows.

**Categorical distributions:**

| Congestion level | Records |
|---|---|
| Free-flow | 92,107 |
| Moderate | 35,818 |
| Unlabelled | 26,624 |
| Heavy | 13,873 |
| Severe | 8,279 |

| Weather condition | Records |
|---|---|
| Clear | 132,715 |
| Cloudy | 35,779 |
| Rain | 6,959 |
| Fog | 1,248 |

---

## 2. Traffic patterns

| Metric | Value |
|--------|------:|
| Mean volume | 431.29 |
| Median volume | 362.0 |
| P95 volume | 996.0 |
| Max volume | 2090.0 |
| Mean speed (km/h) | 42.11 |
| Mean occupancy (%) | 31.163 |
| Busiest hour of day | 8:00 (mean 886.152) |
| Busiest road | NL-006 (mean 564.455) |
| Quietest road | NL-012 (mean 309.903) |

**Peak comparison (mean volume):**

| Segment | Mean volume |
|---------|------------:|
| Morning peak (07–09) | 785.41 |
| Evening peak (16–19) | 720.011 |
| Off-peak | 301.088 |
| Weekday | 472.201 |
| Weekend | 328.329 |

**Mean volume by day of week:**

| Day | Mean volume |
|---|---|
| Mon | 483.844 |
| Tue | 474.158 |
| Wed | 446.988 |
| Thu | 474.137 |
| Fri | 482.49 |
| Sat | 325.565 |
| Sun | 331.23 |

**Mean volume by month:**

| Month | Mean volume |
|---|---|
| Jan | 439.43 |
| Feb | 448.294 |
| Mar | 406.175 |
| Apr | 422.606 |
| May | 441.32 |

The busiest segment (`NL-006`) carries about
**1.8×** the mean volume of the
quietest segment (`NL-012`), confirming strong spatial variation
across the 25-segment corridor.

---

## 3. Congestion insights

| Category | Records | Share |
|----------|--------:|------:|
| Free-flow | 92,107 | 52.10% |
| Moderate | 35,818 | 20.30% |
| Unlabelled | 26,624 | 15.10% |
| Heavy | 13,873 | 7.90% |
| Severe | 8,279 | 4.70% |

- **Congested share** (Moderate + Heavy + Severe): **32.80%**
- **Unlabelled** windows: 26,624 (not imputed)
- **Most congested road:** NL-015 (39.40%)
- **Worst hour:** 9:00 (82.40%)
- **Weekday vs weekend congested share:** 37.60% vs 20.80%

**Congested share by month:**

| Month | Congested share |
|---|---|
| Jan | 33.60% |
| Feb | 34.40% |
| Mar | 30.10% |
| Apr | 32.10% |
| May | 34.00% |

---

## 4. Weather relationships

**Mean traffic volume by weather condition:**

| Weather | Records | Mean volume | Median volume |
|---|---|---|---|
| Clear | 129292 | 437.266 | 367.0 |
| Cloudy | 34833 | 428.895 | 360.0 |
| Fog | 1215 | 217.882 | 181.0 |
| Rain | 6774 | 367.826 | 331.0 |

| Comparison | Mean volume |
|------------|------------:|
| Rainy (is_rainy = 1) | 367.826 |
| Dry (is_rainy = 0) | 433.891 |
| Foggy (is_foggy = 1) | 217.882 |
| Non-foggy | 432.808 |

**Pearson correlations (weather vs traffic):**

| Relationship | Correlation |
|---|---|
| rainfall vs traffic volume | -0.038 |
| temperature vs traffic volume | 0.386 |
| visibility vs avg speed | 0.015 |
| visibility vs traffic volume | 0.073 |
| rainfall vs avg speed | -0.032 |
| temperature vs avg speed | -0.341 |

These are **associations only**. Correlations between weather and traffic are
weak; they do **not** establish causation, and other factors (time of day, day
type, road segment) are not controlled here.

**Accident-risk rate by weather:**

| Weather | Accidents | Risk rate |
|---|---|---|
| Clear | 1098 | 0.80% |
| Cloudy | 269 | 0.80% |
| Fog | 44 | 3.50% |
| Rain | 241 | 3.50% |

---

## 5. Accident-risk observations

**Accident-count distribution (from `accident_count`):**

| Accident count | Records |
|---|---|
| count = 0 | 175,049 |
| count = 1 | 1,637 |
| count = 2 | 15 |

> **Class imbalance (explicit):** the binary target
> `target_accident_risk` (1 if accident_count > 0 else 0) is **highly imbalanced —
> 1,652 positive vs 175,049 negative records
> (0.90% positive, an imbalance ratio of about
> 106.0 : 1)**. Accuracy is therefore a misleading metric; Phase 7+
> modelling must use stratified/weighted evaluation and imbalance-aware metrics.

| Metric | Value |
|--------|------:|
| Risk rate — highest-risk road (NL-006) | 1.20% |
| Risk rate — riskiest hour (8:00) | 1.90% |
| Max accident count in a window | 2 |

**Risk rate by congestion level:**

| Congestion level | Accidents | Risk rate |
|---|---|---|
| Free-flow | 672 | 0.70% |
| Heavy | 235 | 1.70% |
| Moderate | 292 | 0.80% |
| Severe | 197 | 2.40% |

**Risk rate by weather:** see the table in section 4.

---

## 6. Feature relationships

**Top input features correlated with `target_traffic_volume`:**

| Feature | Correlation |
|---|---|
| traffic_volume_lag_1 | 0.934 |
| occupancy_lag_1 | 0.871 |
| traffic_volume_rolling_mean_3 | 0.855 |
| traffic_volume_lag_2 | 0.841 |
| avg_speed_lag_1 | -0.824 |
| occupancy_rolling_mean_3 | 0.797 |
| occupancy_lag_2 | 0.778 |
| signal_timing | 0.761 |
| avg_speed_rolling_mean_3 | -0.753 |
| avg_speed_lag_2 | -0.725 |
| is_peak_hour | 0.717 |
| traffic_volume_lag_3 | 0.707 |

**Top input features correlated with `target_avg_speed`:**

| Feature | Correlation |
|---|---|
| avg_speed_lag_1 | 0.874 |
| occupancy_lag_1 | -0.858 |
| traffic_volume_lag_1 | -0.822 |
| avg_speed_rolling_mean_3 | 0.785 |
| occupancy_rolling_mean_3 | -0.77 |
| signal_timing | -0.763 |
| avg_speed_lag_2 | 0.756 |
| occupancy_lag_2 | -0.753 |
| is_peak_hour | -0.743 |
| traffic_volume_rolling_mean_3 | -0.731 |
| traffic_volume_lag_2 | -0.721 |
| occupancy_lag_3 | -0.601 |

The strongest correlates of the current targets are the **lagged and rolling
traffic features** (`*_lag_*`, `*_rolling_mean_*`), which is expected for a
30-minute-cadence time series (autocorrelation). These are strictly
**historical** values (computed with `shift`), so they are legitimate
predictors and not leakage. Target-derived and future columns were **excluded**
from this analysis; the feature/target overlap is
`none`.

A full feature/target correlation matrix is shown in
`reports/figures/12_feature_correlation_heatmap.png`.

---

## 7. Visualizations

All figures are saved under `reports/figures/`:

- `01_traffic_volume_distribution.png`
- `02_avg_speed_distribution.png`
- `03_occupancy_distribution.png`
- `04_hourly_traffic_trends.png`
- `05_daily_traffic_trends.png`
- `06_monthly_traffic_trends.png`
- `07_congestion_distribution.png`
- `08_roadwise_traffic_comparison.png`
- `09_congestion_heatmap.png`
- `10_weather_vs_traffic.png`
- `11_accident_risk_analysis.png`
- `12_feature_correlation_heatmap.png`
- `13_hourly_traffic_interactive.html`
- `14_roadwise_traffic_interactive.html`

PNG figures are static (Matplotlib / Seaborn); the two `*.html` figures are
interactive Plotly charts (lightweight, CDN-referenced plotly.js).

---

## 8. Data limitations

1. **Structural missingness.** Lag/rolling features are missing for the first
   few windows of each road (warm-up) and across inherited sensor gaps; targets
   for the largest horizons are missing at series ends. These are not imputed.
2. **Unlabelled congestion.** 26,624 windows have no
   `congestion_level` label.
3. **Association, not causation.** All weather/behaviour relationships are
   correlational; confounding by time, day type and location is uncontrolled.
4. **Severe class imbalance** for accident risk (see section 5).
5. **Hourly weather resolution** broadcast to 30-minute windows (inherited from
   Phase 4) smooths sub-hourly weather variation.
6. **Seasonal coverage.** The data span 2025-01-01 →
   2025-05-31 (months 1–5), so annual seasonality is not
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
   features), given the 1.8×
   spread between the busiest and quietest segments.
7. **Treat missing targets as missing**, not zero, during training.
