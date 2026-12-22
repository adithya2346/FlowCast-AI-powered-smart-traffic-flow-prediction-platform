# FlowCast — Phase 4 Integration Report

**Project:** FlowCast — AI-Powered Smart Traffic Flow Prediction Platform
**Phase:** 4 — Data Integration
**Output dataset:** `data/processed/flowcast_integrated.csv`
**Pipeline module:** `src/integrate.py`

---

## 1. Integration methodology

Three analysis-ready tables produced by Phase 3 were combined into a single
integrated traffic dataset while preserving data integrity:

| Step | Source → Target | Operation |
|------|-----------------|-----------|
| 0 | — | Load `traffic_cleaned.csv`, `weather_cleaned.csv`, `calendar_cleaned.csv` (read-only). |
| 1 | — | Standardise join keys: dates → ISO `YYYY-MM-DD`, times → `HH:MM`, station ids whitespace-stripped. |
| 2 | traffic + weather | Left merge on `weather_station_id = station_id`, `date`, and the **hourly** window, validated `many_to_one`. |
| 3 | (result) + calendar | Left merge on the standardised `date`, validated `many_to_one`; calendar flags default to `0` only where absence means "no event". |
| 4 | — | Validate joins (counts, matches, duplicates, fan-out, missingness) and write the output. |

Reusable functions in `src/integrate.py`:

- `load_cleaned()` — load the three cleaned interim tables.
- `standardize_join_keys()` — canonicalise the date / time / id join keys.
- `add_weather_hour()` — derive the containing-hour key from `time`.
- `integrate_traffic_weather()` — traffic + hourly weather.
- `integrate_calendar()` — traffic + calendar events.
- `validate_integration()` / `investigate_unmatched()` — join validation.
- `save_integrated()` — write `data/processed/flowcast_integrated.csv`.
- `integrate_all()` / `main()` — full orchestration.

The traffic record is the **spine**: every integration step is a left join, so no
traffic record is ever dropped and no row is fabricated.

---

## 2. Join keys

| Join | Left key | Right key | Cardinality | Validation |
|------|----------|-----------|-------------|------------|
| Traffic + Weather | `weather_station_id` | `station_id` | many-to-**one** | `validate='many_to_one'` |
| | `date` | `date` | | |
| | `weather_hour` (floored `time`) | `time` (hourly) | | |
| Traffic + Calendar | `date` | `date` | many-to-**one** | `validate='many_to_one'` |

Because the right-hand side of each join is **unique** on its key
(weather: `station_id + date + time`; calendar: `date`) and the merge is
validated `many_to_one`, an unrestricted many-to-many fan-out is structurally
impossible. A guard (`assert_unique_keys`) checks right-side key uniqueness
*before* each merge and raises `ValueError` on any duplicated key.

---

## 3. Weather time-alignment logic

Traffic is recorded every **30 minutes** (`HH:00`, `HH:30`); weather is recorded
every **hour** (`HH:00`). Each traffic `time` is **floored to the containing
hour** to form the derived key `weather_hour` (e.g. `07:30` → `07:00`,
`07:00` → `07:00`). The single hourly weather observation is therefore broadcast
to the two 30-minute traffic windows that fall inside that hour.

Worked example (weather hour `07:00`):

| road_id | time | weather_hour | temperature |
|---------|------|--------------|-------------|
| R1 | 07:00 | 07:00 | 10.0 |
| R1 | 07:30 | 07:00 | 10.0 |

The broadcast is a controlled many-to-one: multiple roads sharing a station in
the same hour all receive the same observation, but the weather table is never
multiplied. Across the full dataset this yields on average
**176,701 ÷ 10,872 ≈ 16.25** traffic rows per weather observation
(25 roads ÷ 3 stations ≈ 8.3 roads/station × 2 windows/hour).

---

## 4. Input and output dimensions

| Table | Rows | Columns |
|-------|-----:|--------:|
| Input: `traffic_cleaned.csv` | 176,701 | 29 |
| Input: `weather_cleaned.csv` | 10,872 | 10 |
| Input: `calendar_cleaned.csv` | 151 | 6 |
| **Output: `flowcast_integrated.csv`** | **176,701** | **45** |

**Row arithmetic:** 176,701 traffic rows + 0 (weather broadcast) + 0 (calendar
broadcast) = **176,701** output rows — traffic rows fully preserved, **0 row
multiplication**.

**Column arithmetic:** 29 traffic + 1 (`weather_hour`) + 8 weather
(`station_id`, `weather_condition`, `temperature`, `rainfall`, `visibility`,
`weather_condition_raw`, `qc_temperature_imputed`, `qc_visibility_imputed`)
+ 1 (`qc_weather_matched`) + 5 calendar (`public_holiday`, `holiday_name`,
`event_flag`, `event_name`, `roadwork_flag`) + 1 (`qc_calendar_matched`) = **45**.

---

## 5. Match and unmatched statistics

| Statistic | Value |
|-----------|------:|
| Traffic rows with a matched weather hour | 176,701 (100.00 %) |
| Traffic rows without a weather hour | **0** |
| Traffic rows with a matched calendar date | 176,701 (100.00 %) |
| Traffic rows without a calendar date | **0** |
| Distinct unmatched weather keys | 0 |
| Distinct unmatched calendar dates | 0 |

Every traffic row matched both a weather observation and a calendar row, so no
unmatched records required investigation. The integration nonetheless **flags**
matches explicitly (`qc_weather_matched`, `qc_calendar_matched`) and **retains**
any unmatched row rather than dropping it, so future/edge data cannot be lost
silently.

**Weather coverage:** the weather table is a complete hourly grid —
3 stations × 151 days × 24 hours = 10,872 rows, unique on
`(station_id, date, time)`. All 3 stations (`WS-CENTRAL`, `WS-NORTH`,
`WS-SOUTH`) and all 151 dates are represented in the traffic data.

**Calendar defaults:** all 151 traffic dates exist in the calendar table, so
**0** calendar flag cells were filled by default (the default-to-0 logic
applies only when a date has no calendar row, verified to mean "no event").

---

## 6. Missing-value statistics

Missingness after integration is **unchanged relative to the Phase 3 interim
data** — the joins introduced **zero** new missing values.

| Column | Missing cells | Origin |
|--------|--------------:|--------|
| `traffic_volume` | 4,587 | Phase 3 — sensor outage / invalid measurement |
| `avg_speed` | 4,579 | Phase 3 — sensor outage / invalid measurement |
| `occupancy` | 4,573 | Phase 3 — sensor outage / invalid measurement |
| `congestion_level` | 26,624 | Phase 3 — unlabelled windows (not imputed) |
| `holiday_name` | 169,690 | Structural (null when `public_holiday = 0`) |
| `event_name` | 169,663 | Structural (null when `event_flag = 0`) |
| Weather columns (`weather_condition`, `temperature`, `rainfall`, `visibility`) | **0** | Fully populated via Phase 3 imputation |
| **Total missing cells** | **379,716** | |

`holiday_name` / `event_name` nulls are **structural** — before integration
they were 145 single-date rows; after the join they are expanded across every
traffic row share of those dates. Weather, calendar flag and all other columns
have no missing values introduced by the integration.

No values were imputed or fabricated during Phase 4.

---

## 7. Duplicate validation

| Check | Duplicate keys |
|-------|---------------:|
| Input traffic on `(road_id, date, time)` | 0 |
| Input weather on `(station_id, date, time)` | 0 |
| Input calendar on `(date)` | 0 |
| Output traffic on `(road_id, date, time)` | **0** |

- **Right-side key uniqueness** was asserted *before* each merge
  (`assert_unique_keys`), guaranteeing `many_to_one` joins.
- **No unexpected row multiplication:** output rows == input traffic rows
  (difference = 0).
- **No duplicate join keys** were produced; each traffic spine row appears
  exactly once in the output.

---

## 8. Integration limitations

1. **Hourly weather resolution.** Weather is broadcast to both 30-minute windows
   within its hour, so sub-hourly weather variation (e.g. a shower that starts
   mid-hour) is not represented. This is an inherent resolution limit of the
   source data, not a defect of the join.
2. **Station-level weather.** Weather is joined at the station level; all roads
   sharing a `weather_station_id` receive identical weather, so intra-station
   spatial variation is not captured.
3. **Calendar granularity is daily.** `date` is the only calendar key; no
   calendar attribute varies within a day.
4. **No new information is generated.** Phase 4 performs integration only — no
   feature engineering, no derived predictors, no modelling. Any future
   encoded/interaction features belong to a later phase.
5. **Residual data-quality missingness is preserved.** The traffic sensor
   missing values inherited from Phase 3 remain missing (flagged, not imputed),
   by design, to avoid fabricating measurements.
6. **Timezone-naive timestamps.** Times are treated as wall-clock `HH:MM` with
   no timezone conversion.
7. **Defensive defaults.** The calendar default-to-`0` rule and the retained
   `qc_*_matched` flags are defensive: they did not trigger on the current data
   (100 % match) but protect data integrity if future data contains dates or
   station-hours that are absent from the weather/calendar tables.

---

## 9. Reproducibility

```powershell
.venv\Scripts\python.exe src\integrate.py          # writes the integrated CSV
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Raw (`data/raw/`) and cleaned (`data/interim/`) inputs are opened read-only and
were verified unchanged (SHA-256) before and after integration.
