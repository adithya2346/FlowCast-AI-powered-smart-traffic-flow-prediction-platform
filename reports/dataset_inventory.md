# FlowCast – Source Dataset Inventory

**Phase 2: Dataset Integration** · Generated from the raw CSVs in `data/raw/`
(read-only validation; no cleaning, merging or feature engineering performed).

| Attribute | Value |
|---|---|
| Ingest module | `src/ingest.py` |
| Raw data directory | `data/raw/` |
| Source directory | `C:\Users\adith\Downloads\e66b00359860d20d922be58a65e87993\` |
| Environment | Python 3.11.18 (`.venv`) |
| Data type framework | pandas 3.1.2 (string columns report dtype `str`) |

---

## 1. Dataset Descriptions

### 1.1 Traffic Sensor Log — `traffic_sensor_log.csv`
Primary telemetry table. One record per **road segment × 30-minute time window**
for the Northline Corridor. Contains numeric traffic measures (volume, speed,
occupancy, travel time), a categorical congestion label, accident counts and
static road attributes. This is the central fact table for the project.

### 1.2 Weather Observations — `weather_observations.csv`
Hourly weather per monitoring station (`WS-CENTRAL`, `WS-NORTH`, `WS-SOUTH`).
Provides condition, temperature, rainfall and visibility. Linked to the traffic
table indirectly through the road segment's `weather_station_id`.

### 1.3 Calendar Events — `calendar_events.csv`
Daily calendar dimension covering public holidays, scheduled events
(concerts, fixtures, expos) and roadwork flags. One record per calendar day.

---

## 2. Dataset Dimensions

| Dataset | Rows | Columns | Expected (rows × cols) | Match |
|---|---:|---:|---|:---:|
| traffic_sensor_log | 178,468 | 17 | 178,468 × 17 | ✅ |
| weather_observations | 10,872 | 7 | 10,872 × 7 | ✅ |
| calendar_events | 151 | 6 | 151 × 6 | ✅ |

All three datasets match the PRD-required dimensions exactly.

---

## 3. Column Information

### 3.1 traffic_sensor_log (17 columns)

| # | Column | Dtype | Notes |
|---:|---|---|---|
| 1 | road_id | str | 25 unique segments |
| 2 | road_name | str | 25 unique names |
| 3 | latitude | float64 | |
| 4 | longitude | float64 | |
| 5 | weather_station_id | str | 3 unique (WS-NORTH / WS-CENTRAL / WS-SOUTH) |
| 6 | date | str | `YYYY-MM-DD` |
| 7 | time | str | `HH:MM` (30-min grid) |
| 8 | traffic_volume | float64 | target; has nulls |
| 9 | vehicle_count | int64 | |
| 10 | vehicle_type_dist | str | nested distribution string (parse in a later phase) |
| 11 | avg_speed | float64 | target; has nulls |
| 12 | occupancy | float64 | has nulls |
| 13 | congestion_level | str | classification target; 4 classes + nulls |
| 14 | travel_time | float64 | derived target |
| 15 | accident_count | int64 | accident-risk signal |
| 16 | signal_timing | int64 | 54 unique integer values |
| 17 | road_capacity | int64 | |

### 3.2 weather_observations (7 columns)

| # | Column | Dtype | Notes |
|---:|---|---|---|
| 1 | station_id | str | 3 stations, 3,624 records each |
| 2 | date | str | `DD/MM/YYYY` (day-first — differs from other tables) |
| 3 | time | str | `HH:MM` (hourly grid) |
| 4 | weather_condition | str | 13 raw spellings (see §7) |
| 5 | temperature | float64 | has nulls |
| 6 | rainfall | float64 | |
| 7 | visibility | float64 | has nulls |

### 3.3 calendar_events (6 columns)

| # | Column | Dtype | Notes |
|---:|---|---|---|
| 1 | date | str | `YYYY-MM-DD` |
| 2 | public_holiday | int64 | 0/1 flag — 6 set |
| 3 | holiday_name | str | null on non-holidays |
| 4 | event_flag | int64 | 0/1 flag — 6 set |
| 5 | event_name | str | null on non-event days |
| 6 | roadwork_flag | int64 | 0/1 flag — 11 set |

---

## 4. Missing-Value Summary

### 4.1 traffic_sensor_log — 40,035 missing cells

| Column | Missing | % of rows |
|---|---:|---:|
| congestion_level | 26,883 | 15.06% |
| traffic_volume | 4,387 | 2.46% |
| occupancy | 4,383 | 2.46% |
| avg_speed | 4,382 | 2.46% |

The four columns are missing together (≈4,383 rows), which is consistent with
sensor-offline windows. `congestion_level` is additionally absent on many rows
that do have volume/speed values.

### 4.2 weather_observations — 278 missing cells

| Column | Missing | % of rows |
|---|---:|---:|
| temperature | 167 | 1.54% |
| visibility | 111 | 1.02% |

### 4.3 calendar_events — 290 missing cells

| Column | Missing | % of rows |
|---|---:|---:|
| holiday_name | 145 | 96.03% |
| event_name | 145 | 96.03% |

These are **structural** nulls (the name only exists when the corresponding flag
is set), not data defects.

---

## 5. Duplicate Summary

| Dataset | Exact duplicate rows | Duplicate natural-key rows | Key |
|---|---:|---:|---|
| traffic_sensor_log | 1,767 | 1,767 | (road_id, date, time) |
| weather_observations | 0 | 0 | (station_id, date, time) |
| calendar_events | 0 | 0 | (date) |

The 1,767 duplicate sensor records need de-duplication in the cleaning phase.
Weather and calendar are unique on their natural keys.

---

## 6. Date Ranges

| Dataset | Date column | Format | Min | Max | Span |
|---|---|---|---|---|---|
| traffic_sensor_log | date | `%Y-%m-%d` | 2025-01-01 | 2025-05-31 | 151 days |
| weather_observations | date | `%d/%m/%Y` | 2025-01-01 | 2025-05-31 | 151 days |
| calendar_events | date | `%Y-%m-%d` | 2025-01-01 | 2025-05-31 | 151 days |

All three tables cover the **same 151-day window (2025-01-01 → 2025-05-31)**.

---

## 7. Categorical Column Profiles

### 7.1 traffic_sensor_log
- **road_id** — 25 unique · **road_name** — 25 unique
- **weather_station_id** — 3 unique: WS-NORTH 64,263 · WS-CENTRAL 57,164 · WS-SOUTH 57,041
- **congestion_level** — 4 classes (excluding null):

| Level | Count |
|---|---:|
| Free-flow | 93,029 |
| Moderate | 36,191 |
| Heavy | 14,008 |
| Severe | 8,357 |
| *(null)* | 26,883 |

- **signal_timing** — 54 unique integer values (range seen 36–45 in the top 10)

### 7.2 weather_observations
- **station_id** — 3 unique, balanced (3,624 each)
- **weather_condition** — **13 raw spellings**, inconsistent casing/spacing:

| Raw value | Count |
|---|---:|
| Clear | 5,647 |
| Cloudy | 1,504 |
| clear | 1,284 |
| CLEAR | 1,237 |
| Overcast | 358 |
| cloudy | 340 |
| Rain | 307 |
| Fog | 59 |
| rain | 48 |
| rainy | 37 |
| RAIN | 34 |
| foggy | 10 |
| FOG | 7 |

Collapsing by concept gives 5 distinct conditions: **Clear, Cloudy, Rain, Fog,
Overcast** — `Overcast` is an extra label beyond the PRD's Clear/Cloudy/Rain/Fog
vocabulary.

### 7.3 calendar_events
- **holiday_name** — 6 unique (New Year's Day, Republic Day, Regional Festival, Spring Holiday, Labour Day, City Foundation Day)
- **event_name** — 6 unique (Marathon Road Closure, Stadium Concert, Trade Expo, Cricket Fixture, Political Rally, Music Festival)
- Flags: `public_holiday` = 6, `event_flag` = 6, `roadwork_flag` = 11

---

## 8. Integration Observations

1. **Temporal alignment is clean.** All three tables span exactly 2025-01-01 →
   2025-05-31 (151 days), so the intended window is fully covered.

2. **Join paths (for Phase 4 — not performed here):**
   - Traffic ⋈ Weather on `road.weather_station_id = weather.station_id` and
     matching `date`/`time`, after normalising the **hourly → 30-minute**
     granularity (each weather hour broadcasts to two 30-min windows).
   - Traffic ⋈ Calendar on `date`.

3. **Date-format mismatch:** `weather_observations.date` uses **DD/MM/YYYY**
   while the other two tables use ISO `YYYY-MM-DD`. This must be parsed before
   any date join.

4. **Weather condition needs harmonisation:** 13 raw variants map to 5 concepts;
   the extended `Overcast` label requires a decision (map to Cloudy, or keep as
   a fifth class).

5. **Expected vs observed windows:** the full grid for 25 segments × 48 windows
   × 151 days = **181,200** rows, but 178,468 are present → **≈2,732 missing
   time windows** (sensor dropouts) before de-duplication.

6. **Classification target is incomplete:** `congestion_level` is null on 15.06%
   of rows, which will require a policy (drop, impute, or model-conditioned).

7. **Duplicate sensor rows:** 1,767 rows duplicate on (road_id, date, time) and
   must be resolved during cleaning.

8. **Nested field:** `vehicle_type_dist` holds a distribution string that must be
   parsed into separate columns (deferred to feature engineering).

9. **Accident signal is sparse:** `accident_count` is dominated by zeros — the
   later accident-risk model will face class imbalance.

10. **Calendar nulls are expected:** `holiday_name` / `event_name` are null unless
    the matching flag is set.

---

*This inventory is generated from a read-only pass over `data/raw/`. No source
data was modified. Cleaning, merging and feature engineering are out of scope
for Phase 2.*
