# FlowCast — Phase 5 Feature Engineering Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 5 — Feature Engineering
**Input dataset:** `data/processed/flowcast_integrated.csv`
**Output dataset:** `data/processed/flowcast_features.csv`
**Pipeline module:** `src/features.py`
**Tests:** `tests/test_features.py`

---

## 1. Data validation

The Phase 4 integrated dataset was loaded read-only and validated before any
transformation. Its SHA-256 was captured before and after the pipeline to prove
it was never modified.

| Check | Result |
|-------|--------|
| Input rows | 176,701 |
| Input columns | 45 |
| Roads (`road_id`) | 25 |
| Duplicate `(road_id, timestamp)` in input | 0 |
| Unparsable timestamps | 0 |
| Output rows | 176,701 (preserved) |
| Duplicate `(road_id, timestamp)` in output | 0 |

A chronological `timestamp` was constructed from `date` + `time`
(`YYYY-MM-DD HH:MM`). Records are sorted by `road_id`, then `timestamp`, before
every sequential calculation.

### 1.1 Inherited date-defect correction (Phase 4)

While validating the input, a defect was found in Phase 4's join-key
standardisation and corrected (with approval) before Phase 5 was finalised.

Phase 4's `_standardize_date()` parsed dates with
`pd.to_datetime(..., format="mixed", dayfirst=True)`. With `format="mixed"`,
already-ISO values were reinterpreted **day-first**, silently **swapping day and
month whenever the day was ≤ 12** (`2025-01-02` → `2025-02-01`,
`2025-05-12` → `2025-12-05`). The interim traffic data spans `2025-01-01 …
2025-05-31`, but the integrated output reported dates up to `2025-12-05`; only
**96 of 151** distinct dates round-tripped unchanged (**~36 % corrupted**).
Weather and calendar keys were corrupted by the same function, so the Phase 4
joins still reported 100 % "match", masking the defect.

Fix applied in `src/integrate.py`: `_standardize_date()` now parses ISO dates
with an explicit `%Y-%m-%d` format first (falling back to `%d/%m/%Y` for
non-ISO source values such as weather `DD/MM/YYYY`). The integrated dataset was
regenerated; its dates now exactly equal the Phase 3 cleaned traffic dates
(151 distinct, `2025-01-01 … 2025-05-31`, 0 out-of-range), and 100 % weather /
calendar match was preserved. All 126 tests pass.

---

## 2. Dimensions

| Table | Rows | Columns |
|-------|-----:|--------:|
| Input: `flowcast_integrated.csv` | 176,701 | 45 |
| **Output: `flowcast_features.csv`** | **176,701** | **96** |

Engineered columns added: **+51** = `+9` time, `+4` cyclical, `+12` lag,
`+5` rolling, `+7` weather (4 one-hots + 3 indicators; `temperature`,
`rainfall`, `visibility` already existed), `+1` calendar (`is_special_day`),
`+1` `timestamp`, `+12` targets. The row count is preserved exactly — no record
is dropped or duplicated.

**Feature/target contract:** 48 input features and 12 target columns, with
**zero overlap** (`feature_target_overlap = []`).

---

## 3. Feature descriptions

### 3.1 Time-based features (9)

| Feature | Description |
|---------|-------------|
| `hour` | Hour of day (0–23) from `timestamp`. |
| `minute` | Minute (0 or 30 — 30-minute cadence). |
| `day_of_week` | 0 = Monday … 6 = Sunday. |
| `day_of_month` | Day of month (1–31). |
| `month` | Month (1–12). |
| `is_weekend` | 1 if `day_of_week ≥ 5`. |
| `is_morning_peak` | 1 if `hour ∈ {7, 8, 9}` (07:00–09:59). |
| `is_evening_peak` | 1 if `hour ∈ {16, 17, 18, 19}` (16:00–19:59). |
| `is_peak_hour` | 1 if morning **or** evening peak. |

### 3.2 Cyclical encodings (4)

| Feature | Formula |
|---------|---------|
| `hour_sin` | `sin(2π · (hour + minute/60) / 24)` |
| `hour_cos` | `cos(2π · (hour + minute/60) / 24)` |
| `day_sin` | `sin(2π · day_of_week / 7)` |
| `day_cos` | `cos(2π · day_of_week / 7)` |

Cyclical encoding keeps hour 23 adjacent to hour 0 and Sunday adjacent to
Monday, which a raw integer index cannot express.

### 3.3 Lag features (12)

For each road independently:
`traffic_volume_lag_{1,2,3,4}`, `avg_speed_lag_{1,2,3,4}`,
`occupancy_lag_{1,2,3,4}` — each `lag_k` is the value **one 30-minute step
earlier × k**.

### 3.4 Rolling features (5)

`traffic_volume_rolling_mean_3`, `traffic_volume_rolling_mean_6`,
`traffic_volume_rolling_mean_12`, `avg_speed_rolling_mean_3`,
`occupancy_rolling_mean_3` — means over the trailing 3 / 6 / 12 steps
(90 min / 3 h / 6 h).

### 3.5 Weather features (10)

`temperature`, `rainfall`, `visibility` (raw numerics); one-hot
`weather_clear`, `weather_cloudy`, `weather_rain`, `weather_fog`; indicators
`is_rainy`, `is_foggy`, `is_low_visibility` (`visibility < 2000 m`).

Weather is an **observation at `t`**, independent of the traffic being
predicted, so it is available at prediction time.

### 3.6 Calendar features (4)

`public_holiday`, `event_flag`, `roadwork_flag` (from Phase 4) and
`is_special_day` = 1 if any of the three is 1.

`holiday_name` / `event_name` are **never used as features**; their structural
nulls are therefore never treated as missing numeric values.

### 3.7 Static road features (4)

`latitude`, `longitude`, `road_capacity`, `signal_timing` — fixed per-road
attributes.

### 3.8 Distribution of the binary/flag features (Level = 1)

| Feature | Rows | Feature | Rows |
|---------|-----:|---------|-----:|
| `is_weekend` | 50,288 | `weather_rain` / `is_rainy` | 6,959 |
| `is_morning_peak` | 22,087 | `weather_fog` / `is_foggy` | 1,248 |
| `is_evening_peak` | 29,441 | `is_low_visibility` | 1,682 |
| `is_peak_hour` | 51,528 | `public_holiday` | 7,011 |
| `weather_clear` | 132,715 | `event_flag` | 7,038 |
| `weather_cloudy` | 35,779 | `roadwork_flag` | 12,876 |
| | | `is_special_day` | 26,925 |

Weather one-hots sum to exactly 1 per row; `visibility` ranges 301–10,000 m.
The dataset now spans `2025-01-01 00:00 … 2025-05-31 23:30` (months 1–5).

---

## 4. Lag and rolling methodology

A row is anchored at timestamp `t`.

* **Lags** use `groupby(road_id).shift(k)`: the value exactly `k` steps before
  `t`. Grouping guarantees lags never cross a road boundary.
* **Rollings** use `groupby(road_id)…shift(1).rolling(w).mean()`: the mean of
  the `w` values **strictly before** `t`. `shift(1)` guarantees the value at
  `t` (the current target source) can never enter its own feature.
* **Grid alignment.** Traffic has 30-minute cadence but the integrated data has
  isolated sensor gaps. To keep every lag exactly one 30-minute step, a
  **complete 30-minute grid is built per road** (`MultiIndex.from_product` over
  the global time range × roads), the sequential values are computed on that
  grid, and the result is restricted back to the observed rows.
  * Grid rows: 181,200 = 25 roads × 151 days × 48 windows
  * Observed rows: 176,701
  * Grid cells added purely for alignment: 4,499
* Engineered values are joined back onto the **original observed rows**, so
  integer/flag columns keep their `int64` dtype (the grid's NaN filler does not
  upcast them).

Because a lag is defined on the complete grid, a missing window yields a
**NaN lag rather than "the value before the gap"** — a gap is never skipped.

---

## 5. Target definitions

Targets are kept in **separate columns** from the model input features.

### 5.1 Current-value targets (4)

| Target | Definition |
|--------|------------|
| `target_traffic_volume` | `traffic_volume` at `t`. |
| `target_avg_speed` | `avg_speed` at `t`. |
| `target_congestion_level` | `congestion_level` at `t` (categorical: Free-flow / Moderate / Heavy / Severe). |
| `target_accident_risk` | **Binary**, documented: `1 if accident_count > 0 else 0`. |

### 5.2 Accident-risk target (documented, not invented)

The source `accident_count` column was investigated first. It is an observed
per-window count (values 0/1/2, maximum 2). The label is defined directly from
it as `accident_count > 0` — no threshold was fabricated and no outside label
was assumed.

| Statistic | Value |
|-----------|------:|
| Definition | `1 if accident_count > 0 else 0` |
| Positive rows | 1,652 (0.9349 %) |
| Negative rows | 175,049 |
| Max `accident_count` | 2 |
| Missing `accident_count` | 0 |

This is a strongly imbalanced target; that is a property of the source data and
is recorded for downstream modelling (Phase 6+), not altered here.

### 5.3 Future prediction targets (8)

For each road, chronologically:

`target_traffic_volume_{30,60,90,120}min` and
`target_avg_speed_{30,60,90,120}min` — the value **30 / 60 / 90 / 120 minutes
after** `t` (= 1 / 2 / 3 / 4 grid steps).

---

## 6. Future prediction alignment

* Future targets use `groupby(road_id).shift(-lead)` on the same complete grid,
  so a 30-minute target is **exactly** the next 30-minute window and never a
  row from another road.
* Aligned **chronologically**: `target_t…_30min` at `t` equals the observed
  value at `t + 30 min`; verified against the real data for every road
  (`tests/test_features.py::TestFutureTargets::test_real_data_future_alignment`
  and the cross-boundary test).
* `NaN` where the horizon crosses a sensor gap or the end of a road's series —
  never filled from a neighbour road.
* **No future information enters the input features.** Future targets are the
  only columns that reference `t + Δ`; every feature column references `t` or
  `t − Δ` only.

---

## 7. Missing-value summary

Missing values are **expected and structural** — they are the warm-up/cool-down
of windowed features and the inherited sensor gaps. Nothing is imputed or
fabricated.

### 7.1 Features (`feature_missing.total = 311,768`)

All missing feature cells are lag/rolling warm-up (a window or step with
insufficient history):

| Feature | Missing | Feature | Missing |
|---------|--------:|---------|--------:|
| `traffic_volume_lag_1` | 8,889 | `traffic_volume_rolling_mean_3` | 25,351 |
| `traffic_volume_lag_2` | 8,893 | `traffic_volume_rolling_mean_6` | 47,063 |
| `traffic_volume_lag_3` | 8,925 | `traffic_volume_rolling_mean_12` | 81,816 |
| `traffic_volume_lag_4` | 8,958 | `avg_speed_rolling_mean_3` | 25,321 |
| `avg_speed_lag_1..4` | 8,880 / 8,882 / 8,919 / 8,947 | `occupancy_rolling_mean_3` | 25,315 |
| `occupancy_lag_1..4` | 8,874 / 8,879 / 8,911 / 8,945 | | |

Time, cyclical, weather, calendar and static features have **no** missing values.

### 7.2 Targets (`target_missing.total = 107,081`)

| Target | Missing | Cause |
|--------|--------:|-------|
| `target_traffic_volume` | 4,587 | Inherited sensor-outage gap at `t` |
| `target_avg_speed` | 4,579 | Inherited sensor-outage gap at `t` |
| `target_congestion_level` | 26,624 | Inherited unlabelled windows (not imputed) |
| `target_accident_risk` | 0 | Defined for every row |
| `target_traffic_volume_{30,60,90,120}min` | 8,894 / 8,908 / 8,902 / 8,956 | Horizon crosses a gap / series end |
| `target_avg_speed_{30,60,90,120}min` | 8,890 / 8,900 / 8,890 / 8,951 | Horizon crosses a gap / series end |

---

## 8. Leakage-prevention methodology

| # | Control | How it is enforced |
|---|---------|--------------------|
| 1 | **No current target inside rolling features** | Rollings apply `shift(1)` before `rolling(w)`, so the value at `t` is excluded. Test `TestNoCurrentTargetLeakage` inserts a 1000-outlier at `t` and asserts the rolling mean is unchanged. |
| 2 | **No future value inside input features** | Lags are `shift(+k)` (past only); rollings are past-only; weather/calendar/static are known at `t`. Only `target_*` columns reference `t + Δ`. |
| 3 | **No cross-road leakage** | Every lag, rolling and future target is computed under `groupby(road_id)`; timestamps are joined on `(road_id, timestamp)`. `TestNoCrossRoadLeakage` proves road R2 never sees R1's values. |
| 4 | **No random splitting / full-dataset fitting** | Phase 5 performs no train/test split and fits no scaler/encoder on the full data; cyclic and one-hot encodings are stateless, deterministic functions. |
| 5 | **Explicit feature/target separation** | `FEATURE_COLUMNS` (48) and `TARGET_COLUMNS` (12) are disjoint (asserted); raw target sources (`traffic_volume`, `avg_speed`, `occupancy`, `congestion_level`, `accident_count`) are deliberately absent from the features. |
| 6 | **Temporal features use only available history** | All temporal features derive from `timestamp` and strictly-past measurements. |

**Feature availability at prediction time.** At `t` a model may use: calendar &
time features (known in advance), weather observed at `t`, static road
attributes, and traffic measurements strictly before `t` (`t−30 … t−720 min`).
It may **not** use any traffic measurement at `t` or later; those are the
targets.

---

## 9. Features excluded and reasons

| Excluded column | Reason |
|-----------------|--------|
| `road_id` | Identifier (categorical key), not a numeric feature. |
| `road_name` | Identifier / free text. |
| `date`, `time`, `timestamp` | Raw keys, superseded by explicit time features. |
| `weather_hour` | Phase 4 join key. |
| `station_id`, `weather_station_id` | Identifiers / join evidence. |
| `weather_condition`, `weather_condition_raw` | Raw category — one-hot encoded into `weather_*`. |
| `vehicle_type_dist` | Raw JSON string (non-numeric). |
| `veh_2W`, `veh_Car`, `veh_LCV`, `veh_HCV` | Present-window composition: a reading at `t`, not history. |
| `vehicle_count` | Duplicate of `traffic_volume`. |
| `traffic_volume`, `avg_speed`, `occupancy` | Present-window target sources (history captured via lags/rollings). |
| `congestion_level` | Present-window classification target. |
| `travel_time` | Present-window target (derived from volume/speed). |
| `accident_count` | Raw target source (encoded as `target_accident_risk`). |
| `holiday_name`, `event_name` | Free text with structural nulls; never numeric features. |
| All `qc_*` columns | Provenance / audit flags, not predictive inputs. |

---

## 10. Reproducibility

```powershell
.venv\Scripts\python.exe src\integrate.py        # (re)writes flowcast_integrated.csv
.venv\Scripts\python.exe src\features.py         # writes flowcast_features.csv
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integrated input is opened read-only and verified unchanged (SHA-256)
before and after feature engineering.
