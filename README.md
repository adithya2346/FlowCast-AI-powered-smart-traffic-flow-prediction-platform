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

# (Later phases) run the pipeline / dashboard:
# python src/ingest.py
# python src/clean.py
# python src/features.py
# streamlit run dashboard/app.py
```

The individual pipeline stages and the dashboard are implemented in later
phases; only the project skeleton exists at present.

---

## Project Status

**Phase 1 – Project Setup** (complete): repository skeleton, environment,
configuration, documentation and version control initialised.

Subsequent phases (data integration, cleaning, feature engineering, EDA,
classical ML, deep learning, evaluation, prediction engine, dashboard,
reporting, testing) follow the FlowCast PRD.
