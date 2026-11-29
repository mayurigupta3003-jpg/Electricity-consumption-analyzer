import io
import os
from datetime import timedelta
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload limit


def generate_synthetic_data(days: int = 120) -> pd.DataFrame:
    """
    Generates realistic synthetic household/office daily electricity usage data (kWh)
    explicitly labeled as synthetic demo data.
    """
    rng = np.random.default_rng(42)
    end_date = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end_date, periods=days, freq="D")

    base_load = 14.5
    day_of_week = dates.dayofweek
    # Higher usage on weekends (Saturday=5, Sunday=6)
    weekend_boost = np.where(day_of_week >= 5, 3.8, 0.0)
    # Smooth seasonal wave
    seasonal_wave = 3.0 * np.sin(2 * np.pi * np.arange(days) / 60.0)
    noise = rng.normal(0, 1.4, size=days)

    units = np.maximum(2.0, base_load + weekend_boost + seasonal_wave + noise)

    # Inject 4 clear synthetic anomalies for demonstration
    anomaly_indices = [18, 47, 83, 105]
    for idx in anomaly_indices:
        if idx < days:
            units[idx] = units[idx] * 1.85 + 8.0

    df = pd.DataFrame({
        "date": dates,
        "units_kwh": np.round(units, 2)
    })
    return df


def validate_and_clean_csv(file_storage) -> pd.DataFrame:
    """
    Validates uploaded CSV structure, parses dates, handles missing/invalid entries,
    and aggregates duplicate dates.
    """
    try:
        raw_bytes = file_storage.read()
        text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
        df = pd.read_csv(text_stream)
    except Exception as exc:
        raise ValueError(f"Unable to read CSV file. Please upload a valid UTF-8 CSV. ({exc})")

    # Normalize column names
    df.columns = [str(col).strip().lower() for col in df.columns]

    required_cols = {"date", "units_kwh"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            "CSV must contain 'date' and 'units_kwh' columns."
        )

    df = df[["date", "units_kwh"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["units_kwh"] = pd.to_numeric(df["units_kwh"], errors="coerce")

    # Drop rows with unparseable dates or NaN units
    df = df.dropna(subset=["date", "units_kwh"])

    # Remove negative consumption entries
    df = df[df["units_kwh"] >= 0]

    # Normalize to date (strip time) and aggregate duplicate dates by sum
    df["date"] = df["date"].dt.normalize()
    df = df.groupby("date", as_index=False)["units_kwh"].sum()
    df = df.sort_values("date").reset_index(drop=True)

    # Reindex to continuous daily frequency to prevent broken lag intervals
    full_range = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_range)
    df.index.name = "date"
    # Interpolate small gaps linearly, then fill edges if any
    df["units_kwh"] = df["units_kwh"].interpolate(method="linear").bfill().ffill()
    df = df.reset_index()
    df["units_kwh"] = df["units_kwh"].round(2)

    if len(df) < 21:
        raise ValueError(
            f"Insufficient data: found {len(df)} valid daily records. "
            "Please provide at least 21 days of daily consumption data for reliable lag-based ML forecasting."
        )

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates strictly causal calendar and lag features (no future data leakage).
    """
    feat_df = df.copy()
    feat_df["day_of_week"] = feat_df["date"].dt.dayofweek
    feat_df["is_weekend"] = (feat_df["day_of_week"] >= 5).astype(int)
    feat_df["day_of_month"] = feat_df["date"].dt.day
    feat_df["month"] = feat_df["date"].dt.month

    # Strict past-only lag and rolling features
    feat_df["lag_1"] = feat_df["units_kwh"].shift(1)
    feat_df["lag_2"] = feat_df["units_kwh"].shift(2)
    feat_df["lag_3"] = feat_df["units_kwh"].shift(3)
    feat_df["lag_7"] = feat_df["units_kwh"].shift(7)
    feat_df["rolling_mean_7"] = feat_df["units_kwh"].shift(1).rolling(window=7).mean()
    feat_df["rolling_std_7"] = feat_df["units_kwh"].shift(1).rolling(window=7).std().fillna(0.0)

    return feat_df


def run_forecasting(df: pd.DataFrame, forecast_days: int) -> dict:
    """
    Evaluates RandomForestRegressor using a chronological 80/20 train-test split
    (preventing future leakage), computes MAE, then retrains on all historical data
    to generate recursive multi-step forecasts for the next 7-30 days.
    """
    feature_cols = [
        "day_of_week",
        "is_weekend",
        "day_of_month",
        "month",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "rolling_mean_7",
        "rolling_std_7",
    ]

    supervised_df = create_features(df).dropna().reset_index(drop=True)

    # Chronological 80/20 split (no shuffling)
    split_idx = max(int(len(supervised_df) * 0.8), len(supervised_df) - 14)
    split_idx = min(split_idx, len(supervised_df) - 3)

    train_df = supervised_df.iloc[:split_idx]
    test_df = supervised_df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df["units_kwh"]
    X_test, y_test = test_df[feature_cols], test_df["units_kwh"]

    eval_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    eval_model.fit(X_train, y_train)
    test_preds = eval_model.predict(X_test)
    mae = float(mean_absolute_error(y_test, test_preds))

    # Retrain on complete supervised history for future recursive forecasting
    final_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(supervised_df[feature_cols], supervised_df["units_kwh"])

    history_dates = list(df["date"])
    history_units = list(df["units_kwh"])
    forecast_records = []

    for step in range(1, forecast_days + 1):
        next_date = history_dates[-1] + timedelta(days=1)
        recent_7 = history_units[-7:]

        row_features = pd.DataFrame([{
            "day_of_week": next_date.dayofweek,
            "is_weekend": int(next_date.dayofweek >= 5),
            "day_of_month": next_date.day,
            "month": next_date.month,
            "lag_1": history_units[-1],
            "lag_2": history_units[-2],
            "lag_3": history_units[-3],
            "lag_7": history_units[-7],
            "rolling_mean_7": float(np.mean(recent_7)),
            "rolling_std_7": float(np.std(recent_7, ddof=1)) if len(recent_7) > 1 else 0.0,
        }])

        pred_kwh = max(0.0, float(final_model.predict(row_features)[0]))
        pred_kwh = round(pred_kwh, 2)

        history_dates.append(next_date)
        history_units.append(pred_kwh)

        forecast_records.append({
            "date": next_date.strftime("%Y-%m-%d"),
            "predicted_units_kwh": pred_kwh,
            "day_name": next_date.strftime("%a")
        })

    return {
        "mae_kwh": round(mae, 2),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "forecast": forecast_records,
        "total_forecast_kwh": round(sum(r["predicted_units_kwh"] for r in forecast_records), 2)
    }


def detect_anomalies(df: pd.DataFrame) -> list:
    """
    Uses Isolation Forest on consumption levels and day-of-week context
    to flag unusual electricity consumption days.
    """
    anom_df = df.copy()
    anom_df["day_of_week"] = anom_df["date"].dt.dayofweek
    anom_df["rolling_7_baseline"] = (
        anom_df["units_kwh"].rolling(window=7, min_periods=1).median()
    )
    anom_df["deviation_from_baseline"] = anom_df["units_kwh"] - anom_df["rolling_7_baseline"]

    features = anom_df[["units_kwh", "day_of_week", "deviation_from_baseline"]]

    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=42
    )
    preds = iso_forest.fit_predict(features)
    scores = iso_forest.decision_function(features)

    anom_df["is_anomaly"] = preds == -1
    anom_df["anomaly_score"] = np.round(scores, 4)

    anomalies = []
    for _, row in anom_df[anom_df["is_anomaly"]].iterrows():
        baseline = row["rolling_7_baseline"]
        pct_diff = ((row["units_kwh"] - baseline) / baseline * 100.0) if baseline > 0 else 0.0
        anomalies.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "units_kwh": round(float(row["units_kwh"]), 2),
            "baseline_kwh": round(float(baseline), 2),
            "deviation_pct": round(float(pct_diff), 1),
            "type": "High Spike" if row["units_kwh"] >= baseline else "Unusual Drop"
        })

    return anomalies


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        mode = request.form.get("mode", "upload")
        rate_per_unit = float(request.form.get("rate_per_unit", 7.5))
        forecast_days = int(request.form.get("forecast_days", 14))

        if rate_per_unit <= 0 or rate_per_unit > 1000:
            return jsonify({"error": "Please enter a valid per-unit rate between ₹0.01 and ₹1000."}), 400

        if forecast_days < 7 or forecast_days > 30:
            return jsonify({"error": "Forecast horizon must be between 7 and 30 days."}), 400

        is_synthetic = False
        if mode == "demo":
            df = generate_synthetic_data(days=120)
            is_synthetic = True
        else:
            if "file" not in request.files or request.files["file"].filename == "":
                return jsonify({"error": "Please select a CSV file to upload, or click 'Load Synthetic Demo Data'."}), 400
            df = validate_and_clean_csv(request.files["file"])

        # Core KPI metrics
        total_kwh = round(float(df["units_kwh"].sum()), 2)
        daily_avg_kwh = round(float(df["units_kwh"].mean()), 2)
        max_idx = df["units_kwh"].idxmax()
        highest_day = {
            "date": df.loc[max_idx, "date"].strftime("%Y-%m-%d"),
            "units_kwh": round(float(df.loc[max_idx, "units_kwh"]), 2)
        }
        estimated_bill = round(total_kwh * rate_per_unit, 2)

        # Monthly aggregation
        monthly_df = df.copy()
        monthly_df["month_label"] = monthly_df["date"].dt.strftime("%Y-%m")
        monthly_grouped = monthly_df.groupby("month_label", as_index=False)["units_kwh"].sum()
        monthly_series = [
            {"month": row["month_label"], "units_kwh": round(float(row["units_kwh"]), 2)}
            for _, row in monthly_grouped.iterrows()
        ]

        # Anomaly detection
        anomalies = detect_anomalies(df)
        anomaly_dates = {a["date"] for a in anomalies}

        daily_series = [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "units_kwh": round(float(row["units_kwh"]), 2),
                "is_anomaly": row["date"].strftime("%Y-%m-%d") in anomaly_dates
            }
            for _, row in df.iterrows()
        ]

        # Random Forest Forecasting
        forecast_result = run_forecasting(df, forecast_days=forecast_days)
        forecast_estimated_bill = round(forecast_result["total_forecast_kwh"] * rate_per_unit, 2)

        return jsonify({
            "is_synthetic_demo": is_synthetic,
            "data_source_label": (
                "SYNTHETIC DEMO DATA (Simulated dataset for preview only — not real meter readings)"
                if is_synthetic else
                "UPLOADED METER CSV DATA"
            ),
            "record_count": int(len(df)),
            "date_range": {
                "start": df["date"].min().strftime("%Y-%m-%d"),
                "end": df["date"].max().strftime("%Y-%m-%d")
            },
            "rate_per_unit": round(rate_per_unit, 2),
            "kpis": {
                "total_kwh": total_kwh,
                "daily_avg_kwh": daily_avg_kwh,
                "highest_day": highest_day,
                "estimated_bill": estimated_bill,
                "forecast_total_kwh": forecast_result["total_forecast_kwh"],
                "forecast_estimated_bill": forecast_estimated_bill
            },
            "billing_disclaimer": (
                "Energy charge estimate only (Units × Per-Unit Rate). "
                "Taxes, electricity duty, fixed/demand charges, fuel adjustments, and progressive tariff slabs are NOT included."
            ),
            "daily_series": daily_series,
            "monthly_series": monthly_series,
            "forecast_data": forecast_result,
            "anomalies": anomalies
        })

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as exc:
        return jsonify({"error": f"Unexpected processing error: {str(exc)}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)