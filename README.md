# FlowCast – AI-Powered Smart Traffic Flow Prediction Platform

FlowCast is a short-horizon traffic forecasting system for the **Northline
Corridor**, a 25-segment arterial road network. It ingests historical
road-sensor telemetry, weather observations and calendar signals, and produces
forward-looking forecasts of traffic conditions per road segment and 30-minute
time window.

> **Scope note:** FlowCast is a decision-support system built on *historical
> sensor data*. It does not consume live traffic feeds and does not control
> signals.

---

## Overview

The platform predicts, for each road segment and time window:

- **Traffic volume**
- **Average vehicle speed**
- **Congestion level** (Free-flow / Moderate / Heavy / Severe)
- **Estimated travel time**
- **Accident risk probability**

Results are surfaced through an interactive Streamlit dashboard for corridor
operations staff.

The project follows a modular pipeline:

```
raw tables → ingest/validate → clean/merge → features → EDA → classical ML / deep learning → dashboard
```

---

## Objectives

**Product objectives**

- Forecast traffic volume and average speed 30–120 minutes ahead.
- Classify near-term congestion level per segment and time window.
- Estimate segment and corridor travel time from predicted flow and speed.
- Score accident risk per segment and window as a probability.
- Attach a confidence estimate to every forecast.
- Present all outputs, historical analytics and model diagnostics in one dashboard.

**Engineering objectives**

- Integrate heterogeneous sources into a single analysis-ready dataset.
- Document and repair real data-quality defects with a reproducible pipeline.
- Build, tune and compare classical ML models on regression and classification targets.
- Implement and train a recurrent (LSTM/GRU) sequence model from scratch and benchmark it against classical baselines.
- Use a time-aware evaluation protocol with the correct metric per task.
- Package the system so every result is reproducible end-to-end.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Numerics & data | NumPy, Pandas |
| Classical ML | scikit-learn, XGBoost |
| Deep learning | PyTorch (LSTM/GRU) |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Notebooks | Jupyter |
| Utilities | PyYAML, joblib, tqdm |
| Version control | Git |

---

## Project Structure

```
AI-Powered Smart Traffic Flow Prediction Platform/
├── data/
│   ├── raw/              # source tables as delivered (read-only)
│   ├── interim/          # cleaned, pre-merge intermediates
│   └── processed/        # analysis-ready, versioned dataset
├── notebooks/            # EDA and experiment notebooks
├── src/                  # ingest, clean, features, models, evaluation
├── models/               # persisted models + model cards
├── reports/              # data-quality and analysis reports
│   └── figures/          # generated figures
├── dashboard/            # Streamlit application
├── tests/                # unit and pipeline tests
├── requirements.txt
├── config.yaml
├── .gitignore
└── README.md
```

---

## Installation

Requires **Python 3.11**.

```powershell
# 1. Clone / open the project directory

# 2. Create the virtual environment with Python 3.11
python3.11 -m venv .venv

# 3. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install -r requirements.txt
```

---

## Execution

```powershell
# Activate the environment first
.\.venv\Scripts\Activate.ps1

# Run the pipeline (each stage is idempotent)
python -m src.ingest
python -m src.clean
python -m src.integrate
python -m src.features
python -m src.eda
python -m src.ml_models
python -m src.optimize
python -m src.deep_learning
python -m src.benchmark
python -m src.prediction_engine

# Launch the dashboard
streamlit run dashboard/app.py
```

---

## Dashboard

The Streamlit dashboard (`dashboard/app.py`) is a dark traffic-command-centre
with sidebar navigation. It ships nine required views plus a landing page and a
data/reports module:

1. **Live prediction** — observed conditions and current-window + horizon forecasts.
2. **Historical trends** — volume/speed timelines and hourly/daily profiles.
3. **Congestion heatmap** — observed and forecast congestion by hour/day.
4. **Road comparison** — observed vs predicted metrics across segments.
5. **Model performance** — MAE/RMSE/R²/MAPE, accuracy/macro-F1, actual vs predicted.
6. **Feature importance** — top-20 drivers per task, with explainability notes.
7. **Forecast visualization** — 30/60/90/120-minute volume and speed fan charts.
8. **Prediction confidence** — confidence scores, ±90 % intervals, reliability evidence.
9. **Weather vs traffic** — condition/rainfall/temperature/visibility relationships.

Plus **Data & reports**: dataset upload, schema validation, data-quality summary,
model information, a prediction interface, CSV export, and Markdown/PDF reports.

> **Scope note:** every output is generated from the *historical* dataset and the
> persisted models — the dashboard does not consume a live feed.

---

## Testing

```powershell
python -m unittest discover -s tests -v
```

The suite covers ingestion, cleaning, integration, feature engineering, classical
ML, optimisation, benchmarking, the prediction engine and the dashboard
(including headless rendering of every view). See
[reports/final_testing_report.md](reports/final_testing_report.md) for the full
results and the PRD acceptance checklist.

---

## Project Status

All phases (1–18) are complete: project setup, ingestion, cleaning,
integration, feature engineering, EDA, classical ML baselines, model
optimisation, deep learning, benchmarking, the multi-horizon prediction engine,
and the interactive dashboard, with a passing end-to-end test suite.

Key reports: `reports/data_quality.md`, `reports/eda_report.md`,
`reports/feature_engineering_report.md`, `reports/classical_ml_baseline_report.md`,
`reports/model_optimization_report.md`, `reports/deep_learning_report.md`,
`reports/model_benchmark_report.md`, `reports/final_testing_report.md`.
