#!/usr/bin/env python3
"""Standalone Linear Regression training and evaluation script.

Loads `data/pricing_dataset.csv`, engineers six predictive features, splits the
data chronologically (80% train / 20% test), fits an Ordinary Least Squares
Linear Regression model, evaluates both raw and >= 1.0 clipped predictions,
prints learned coefficients, and saves the fitted bundle to:
    models/linear_regression_model.pkl
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "pricing_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "linear_regression_model.pkl"

FEATURES = [
    "demand_supply_ratio",
    "rain",
    "temp_c",
    "log_demand",
    "log_supply",
    "is_weekend",
]
TARGET = "surge_multiplier_noisy"


def main() -> None:
    # 1. Load and clean the dataset
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= "2023-01-01"].copy()

    # 2. Feature engineering (identical across all three models)
    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df = df.drop(columns=["hour", "temp", "is_rainy", "weather_main"], errors="ignore")

    # 3. Chronological train/test split (first 80% of unique hours -> train)
    hours = np.sort(df["timestamp"].unique())
    cut = hours[int(len(hours) * 0.8)]
    train = df[df["timestamp"] < cut]
    test = df[df["timestamp"] >= cut]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # 4. Train Ordinary Least Squares Linear Regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Save fitted model bundle (model + feature list)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Model saved successfully to: {MODEL_PATH}")

    # 6. Evaluate raw and clipped (>= 1.0) predictions
    y_pred_raw = model.predict(X_test)
    y_pred_clipped = np.clip(y_pred_raw, 1.0, None)

    print("\n---------------- Model Evaluation (Test Set) ----------------")
    for label, preds in [("Raw OLS", y_pred_raw), ("Clipped (>= 1.0)", y_pred_clipped)]:
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{label:18s} | MSE: {mse:.6f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")

    print(f"Train R² (raw):      {model.score(X_train, y_train) * 100:.2f}%")
    print(f"Test  R² (raw):      {model.score(X_test, y_test) * 100:.2f}%")
    print(f"Test  R² (clipped):  {r2_score(y_test, y_pred_clipped) * 100:.2f}%")
    print(f"Predictions < 1.0:   {(y_pred_raw < 1.0).sum():,} / {len(y_test):,} ({(y_pred_raw < 1.0).mean():.1%})")

    # 7. Inspect learned weights and intercept
    print("\n---------------- Learned Weights & Intercept ----------------")
    print(f"Intercept (b0): {model.intercept_:.5f}")
    for feature, weight in zip(FEATURES, model.coef_):
        print(f"  {feature:22s}: {weight:+.5f}")

    # 8. Example prediction
    sample = pd.DataFrame(
        [
            {
                "demand_supply_ratio": 1.0,
                "rain": 1,
                "temp_c": 12.96,
                "log_demand": np.log1p(7),
                "log_supply": np.log1p(7),
                "is_weekend": 0,
            }
        ]
    )[FEATURES]
    print(f"\nSample prediction (raw):     {model.predict(sample)[0]:.4f}")
    print(f"Sample prediction (clipped): {max(1.0, float(model.predict(sample)[0])):.4f}")


if __name__ == "__main__":
    main()
