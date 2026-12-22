# FlowCast – Data Quality Report

**Phase 3: Data Cleaning and Preprocessing** · All figures below are produced by
`src/clean.py` from the raw tables in `data/raw/`. Raw files are never modified
(verified by SHA-256 before/after). No merging or ML training was performed.

| Attribute | Value |
|---|---|
| Cleaning module | `src/clean.py` |
| Input | `data/raw/*.csv` (read-only) |
| Output | `data/interim/*_cleaned.csv` |
| Environment | Python 3.11.18 · pandas 3.1.2 |
| Tests | `tests/test_clean.py` |

---

## 1. Cleaning Operations Performed

| # | Dataset | Operation |
|---|---|---|
| 1 | traffic | Remove duplicate keys `(road_id, date, time)` — one row kept per key |
| 2 | traffic | Standardise `date` to ISO `YYYY-MM-DD`, `time` to `HH:MM` |
| 3 | traffic | Mark invalid measurements as missing (negative volume, speed > 200, occupancy > 100) |
| 4 | traffic | Add `qc_*` provenance flags (missing / invalid) |
| 5 | traffic | Parse `vehicle_type_dist` (JSON) into four component columns |
| 6 | weather | Parse `date` from `DD/MM/YYYY` to ISO `YYYY-MM-DD`, `time` to `HH:MM` |
| 7 | weather | Standardise `weather_condition` to `Clear / Cloudy / Rain / Fog`; keep raw value |
| 8 | weather | Impute `temperature` & `visibility` by per-station time-ordered interpolation |
| 9 | calendar | Parse `date` to ISO; retain structural nulls in `holiday_name` / `event_name` |
| 10 | all | No datasets merged; no ML models trained |

---

## 2. Before-and-After Row Counts

| Dataset | Rows before | Rows after | Rows removed | Columns before | Columns after |
|---|---:|---:|---:|---:|---:|
| traffic_sensor_log | 178,468 | **176,701** | 1,767 (duplicates) | 17 | 29 |
| weather_observations | 10,872 | **10,872** | 0 | 7 | 10 |
| calendar_events | 151 | **151** | 0 | 6 | 6 |

Added columns are the provenance flags and parsed vehicle components (traffic)
and the preserved raw weather label + imputation flags (weather). No rows were
deleted other than traffic duplicates.

---

## 3. Duplicate Handling (Traffic)

* Duplicate key: `(road_id, date, time)`.
* Duplicate groups found: **1,767**, each of size 2 → 3,534 rows involved.
* **Investigation:** every group was an **exact full-row duplicate** (`drop_duplicates()`
  reduced each group to 1 row) — there were **0 conflicting groups**, so no group
  contained differing measurement values.
* **Selection strategy:** keep the **first** occurrence per key (file order),
  drop the rest. Because the rows are identical, the retained record is
  unambiguous and no information is lost.
* **Verification:** duplicate keys remaining after cleaning = **0**
  (`duplicate_keys_remaining = 0`).

---

## 4. Missing-Value Statistics

### 4.1 Traffic

Original missingness (raw, 178,468 rows):

| Column | Missing before | Missing after | Change | Action |
|---|---:|---:|---:|---|
| traffic_volume | 4,387 | 4,587 | +200¹ | left missing, flagged |
| avg_speed | 4,382 | 4,579 | +197¹ | left missing, flagged |
| occupancy | 4,383 | 4,573 | +190¹ | left missing, flagged |
| congestion_level | 26,883 | 26,624 | −259² | left missing, flagged |

¹ Net change = duplicates removed that were themselves missing, plus invalid
values converted to missing.
² Reflects duplicate rows removed; **no congestion labels were imputed.**

Missingness structure (raw):
* **4,370 rows** had volume, speed **and** occupancy missing **together** — these
  are whole-row **sensor outages**. After de-duplication **4,331** such rows remain.
* `congestion_level` is missing on **26,236** rows that *do* have numeric
  measurements and on a small overlap with outage rows — i.e. label gaps are
  largely independent of sensor gaps.

**Decision — no imputation of traffic sensor metrics.** The missingness is
*systematic* (sensor outages and unlabelled windows), not missing-at-random, and
`traffic_volume` / `avg_speed` are **prediction targets**. Imputing them would
fabricate ground truth and risk target leakage. Values are therefore retained as
missing and flagged with `qc_volume_missing`, `qc_speed_missing`,
`qc_occupancy_missing`, `qc_congestion_missing`. **No congestion label was
invented** (verified: the only non-null labels remain Free-flow / Moderate /
Heavy / Severe).

### 4.2 Weather — imputed

| Column | Missing before | Imputed | Missing after | Method |
|---|---:|---:|---:|---|
| temperature | 167 | 167 | 0 | per-station linear interpolation, station-median fallback |
| visibility | 111 | 111 | 0 | per-station linear interpolation, station-median fallback |

**Justification:** weather variables are strongly autocorrelated in time, and the
gaps are small (1.5 % / 1.0 %), so interpolation from the same station's
neighbouring hours is statistically defensible. Every imputed cell is flagged
(`qc_temperature_imputed`, `qc_visibility_imputed`) so downstream steps can
exclude them if desired.

### 4.3 Calendar — structural nulls preserved

| Column | Nulls | Treatment |
|---|---:|---|
| holiday_name | 145 | **kept** — null unless `public_holiday == 1` |
| event_name | 145 | **kept** — null unless `event_flag == 1` |

These are **structural**, not errors, and were intentionally **not** imputed.

---

## 5. Invalid Measurement Statistics

Applied bounds: volume ≥ 0; speed ≤ 200 km/h; occupancy ≤ 100 %.

| Check | Invalid rows (raw) | Invalid rows (deduplicated) | Treatment |
|---|---:|---:|---|
| negative `traffic_volume` | 241 | **239** | marked missing + `qc_volume_invalid` |
| `avg_speed` > 200 km/h | 237 | **236** | marked missing + `qc_speed_invalid` |
| `occupancy` > 100 % | 234 | **229** | marked missing + `qc_occupancy_invalid` |
| rows with ≥ 1 invalid value | 712 | **704** | audit flags set |

* The three conditions do **not** overlap on the same row (no row was triple-invalid).
* **Strategy:** the true reading is unknown, so the value is set to missing rather
  than deleted or "corrected". The affected rows are preserved in the output with
  explicit audit flags. Example invalid values seen: volume −53, speed 319.6 km/h,
  occupancy 259.9 %.

---

## 6. Weather Category Mapping

Raw `weather_condition` contained **13 spellings**; all mapped (0 unmapped).

| Raw value | Count | → Standardised |
|---|---:|---|
| Clear | 5,647 | Clear |
| clear | 1,284 | Clear |
| CLEAR | 1,237 | Clear |
| Cloudy | 1,504 | Cloudy |
| cloudy | 340 | Cloudy |
| **Overcast** | **358** | **Cloudy** |
| Rain | 307 | Rain |
| rain | 48 | Rain |
| rainy | 37 | Rain |
| RAIN | 34 | Rain |
| Fog | 59 | Fog |
| foggy | 10 | Fog |
| FOG | 7 | Fog |

Resulting distribution:

| Category | Count |
|---|---:|
| Clear | 8,168 |
| Cloudy | 2,202 |
| Rain | 426 |
| Fog | 76 |

**Overcast decision:** *Overcast* denotes a fully cloud-covered sky, which is the
same physical condition family as *Cloudy*, so it is mapped to **Cloudy**. To
avoid silently discarding information, the **original label is preserved** in the
new `weather_condition_raw` column.

---

## 7. Date & Time Parsing Results

| Dataset | Source format | Parsed to | Parse errors |
|---|---|---|---:|
| traffic_sensor_log | `YYYY-MM-DD`, `HH:MM` | ISO date, `HH:MM` | 0 |
| weather_observations | **`DD/MM/YYYY`**, `HH:MM` | ISO date, `HH:MM` | 0 |
| calendar_events | `YYYY-MM-DD` (no time column) | ISO date | 0 |

* The weather day-first format was confirmed correct (day values > 12 occur,
  which rules out month-first interpretation).
* Time standardised to zero-padded `HH:MM`; traffic uses 48 half-hourly slots,
  weather 24 hourly slots.
* All dates span **2025-01-01 → 2025-05-31** across the three tables.
* Parsing uses explicit `strptime` formats with `errors="coerce"`; unparseable
  values would be counted in `date_parse_errors` (all zero here).

---

## 8. Vehicle Distribution Parsing Results

`vehicle_type_dist` holds a JSON object string, e.g.
`{"2W": 0.37, "Car": 0.43, "LCV": 0.11, "HCV": 0.09}`.

* Parsed with `json.loads` — **never `eval()`** (a malicious-input unit test
  confirms embedded code is not executed).
* Four component columns extracted: `veh_2W`, `veh_Car`, `veh_LCV`, `veh_HCV`.
* Rows parsed successfully: **176,701 / 176,701** · **Failed: 0**.
* Components validated as fractions summing to ≈ 1.0.
* `qc_vehicle_dist_parsed` flags any failure (none observed).

---

## 9. Output Files

| File | Rows | Columns |
|---|---:|---:|
| `data/interim/traffic_cleaned.csv` | 176,701 | 29 |
| `data/interim/weather_cleaned.csv` | 10,872 | 10 |
| `data/interim/calendar_cleaned.csv` | 151 | 6 |

Provenance columns added:

* **Traffic** — `qc_volume_missing`, `qc_speed_missing`, `qc_occupancy_missing`,
  `qc_congestion_missing`, `qc_volume_invalid`, `qc_speed_invalid`,
  `qc_occupancy_invalid`, `qc_vehicle_dist_parsed`, plus `veh_2W`, `veh_Car`,
  `veh_LCV`, `veh_HCV`.
* **Weather** — `weather_condition_raw`, `qc_temperature_imputed`,
  `qc_visibility_imputed`.

---

## 10. Cleaning Decisions and Limitations

**Decisions**
1. Exact-duplicate traffic rows are dropped (keep first) — no conflict resolution needed.
2. Traffic sensor metrics are **not** imputed (systematic missingness + target columns).
3. Congestion labels are **never** imputed.
4. Weather temperature/visibility are interpolated per station and flagged.
5. Calendar name columns keep their structural nulls.
6. Invalid physical values become missing and are audited, not deleted.
7. `Overcast` → `Cloudy`, with the raw label retained.

**Limitations / carried-forward issues**
1. `traffic_volume` (4,587), `avg_speed` (4,579), `occupancy` (4,573) remain
   missing after cleaning (2.6 %); `congestion_level` remains missing on 26,624
   rows (15.1 %). Downstream models must mask or drop these.
2. Deduplication assumes the retained first record is authoritative; the data
   provides no timestamp to break ties (rows are identical, so this is safe).
3. Weather imputation assumes temporal smoothness; long outages within a single
   station could be less accurate (none were long enough to trigger the fallback).
4. Invalid values are converted to missing, so ~704 traffic rows lose one
   measurement and cannot be recovered.
5. `data/interim/` is git-ignored — cleaned CSVs are reproducible artifacts, not
   committed source.
6. No cross-dataset merging, feature engineering or modelling has been performed;
   those belong to later phases.

---

*Generated by `src/clean.py`. Raw data in `data/raw/` was verified unchanged.
Phase 4 has not been started.*
