# Electricity Consumption Analyzer

A full-stack Python Flask + Machine Learning web dashboard for analyzing daily electricity usage, detecting abnormal consumption spikes, estimating base energy bills, and forecasting future demand.

## Features
- **CSV Validation & Cleaning:** Parses `date` and `units_kwh`, removes invalid entries, aggregates duplicate dates, and fills minor gaps safely.
- **KPI & Bill Estimator:** Displays total consumption, daily average, peak usage day, and estimated base energy charges (with an explicit disclaimer excluding taxes, fixed charges, and tariff slabs).
- **Interactive Charts:** Daily consumption timeline (with highlighted anomalies), monthly totals, and multi-day forecast visualization built with Chart.js.
- **ML Forecasting (Random Forest Regressor):** Uses calendar features and past-only lag/rolling features (`lag_1`, `lag_2`, `lag_3`, `lag_7`, `rolling_mean_7`, `rolling_std_7`), evaluated via a chronological 80/20 split (MAE reported) with recursive forecasting for 7–30 days.
- **Anomaly Detection (Isolation Forest):** Flags unusual consumption spikes or drops against local weekly medians.
- **Synthetic Demo Mode & CSV Export:** Built-in 120-day synthetic demo dataset (clearly labeled) and one-click forecast CSV download.

## How to Run Locally

### 1. Create and navigate to the project directory
```bash
mkdir electricity-consumption-analyzer
cd electricity-consumption-analyzer