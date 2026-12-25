#!/usr/bin/env python3
"""Standalone Support Vector Regression (SVR, RBF kernel) training & tuning script.

Loads `data/pricing_dataset.csv`, engineers six features, performs strict
chronological assertions, compares Mean Baseline & Linear Regression against
StandardScaler + SVR(kernel="rbf"), runs a 3x3 (C, epsilon) grid search on an
inner chronological validation slice, and saves the trained pipeline to:
    models/svr_demand_surge_model.joblib
"""

from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "pricing_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "svr_demand_surge_model.joblib"
FAST_MODE = False

FEATURES = [
    "demand_supply_ratio",
    "rain",
    "temp_c",
    "log_demand",
    "log_supply",
    "is_weekend",
]
TARGET = "surge_multiplier_noisy"


def get_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R²."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def predict_surge(model, X) -> np.ndarray:
    """Predict surge multiplier and clip to the valid domain [1.0, +inf)."""
    return np.clip(model.predict(X), 1.0, None)


def regression_accuracy(y_true, y_pred, tolerance: float = 0.05) -> float:
    """Share of predictions whose relative error is within tolerance."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float((np.abs((y_true - y_pred) / y_true) <= tolerance).mean())


def main() -> None:
    # 1. Load dataset & apply preprocessing
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= "2023-01-01"].copy()

    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df = df.drop(columns=["hour", "temp", "is_rainy", "weather_main"], errors="ignore")

    # 2. Chronological 80/20 train-test split (zero temporal leakage)
    hours = np.sort(df["timestamp"].unique())
    cut = hours[int(len(hours) * 0.8)]
    train = df[df["timestamp"] < cut]
    test = df[df["timestamp"] >= cut]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # 3. Data-integrity & anti-leakage assertions
    assert df["timestamp"].notna().all(), "Some timestamps failed to parse."
    assert (df["supply"] > 0).all(), "Supply must be strictly greater than 0."
    assert train["timestamp"].max() < test["timestamp"].min(), "Train/test overlap in time!"
    assert not X_train.isna().any().any() and not X_test.isna().any().any(), "NaNs found in features."

    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Train period: {train['timestamp'].min()} -> {train['timestamp'].max()}")
    print(f"Test  period: {test['timestamp'].min()} -> {test['timestamp'].max()}")

    scores = {}

    # 4. Mean Baseline & Scaled Linear Regression Baselines
    mean_train_pred = np.full(len(y_train), y_train.mean())
    mean_test_pred = np.full(len(y_test), y_train.mean())
    scores["Mean baseline | train"] = get_metrics(y_train, mean_train_pred)
    scores["Mean baseline | test"] = get_metrics(y_test, mean_test_pred)

    lin = Pipeline([("scaler", StandardScaler()), ("lin", LinearRegression())])
    lin.fit(X_train, y_train)
    scores["LinReg (clipped) | train"] = get_metrics(y_train, predict_surge(lin, X_train))
    scores["LinReg (clipped) | test"] = get_metrics(y_test, predict_surge(lin, X_test))

    print("\n---------------- Baselines ----------------")
    print(pd.DataFrame(scores).T.round(4))

    # 5. Train StandardScaler + RBF SVR Pipeline
    svr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=1, epsilon=0.02, gamma="scale", cache_size=1000)),
        ]
    )

    if FAST_MODE:
        fit_rows = train.sample(8000, random_state=0)
        X_fit, y_fit = fit_rows[FEATURES], fit_rows[TARGET]
    else:
        X_fit, y_fit = X_train, y_train

    t0 = time.perf_counter()
    svr.fit(X_fit, y_fit)
    elapsed = time.perf_counter() - t0
    n_sv = len(svr.named_steps["svr"].support_)
    print(f"\nSVR trained on {len(X_fit):,} rows in {elapsed:.2f}s ({n_sv:,} support vectors)")

    # 6. Evaluate SVR
    scores["SVR (RBF) | train"] = get_metrics(y_train, predict_surge(svr, X_train))
    scores["SVR (RBF) | test"] = get_metrics(y_test, predict_surge(svr, X_test))

    print("\n---------------- Full Evaluation Table ----------------")
    print(pd.DataFrame(scores).T.round(4))

    test_acc5 = regression_accuracy(y_test, predict_surge(svr, X_test))
    train_acc5 = regression_accuracy(y_train, predict_surge(svr, X_train))
    gap = scores["SVR (RBF) | train"]["R2"] - scores["SVR (RBF) | test"]["R2"]
    ratio = scores["SVR (RBF) | test"]["MSE"] / scores["Mean baseline | test"]["MSE"]
    print(f"\nSVR test MSE is {ratio:.1%} of Mean Baseline test MSE")
    print(f"Train–Test R² gap: {gap:+.4f}")
    print(f"Within ±5% accuracy: train={train_acc5:.2%} | test={test_acc5:.2%}")

    # 7. Hyperparameter sensitivity grid on inner chronological validation split
    train_hours = np.sort(train["timestamp"].unique())
    val_cut = train_hours[int(len(train_hours) * 0.8)]
    fit_part = train[train["timestamp"] < val_cut].sample(8000, random_state=0)
    val_part = train[train["timestamp"] >= val_cut]

    tuning_rows = []
    for C, eps in product([0.5, 1, 5], [0.01, 0.02, 0.05]):
        m = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=C, epsilon=eps, gamma="scale"))])
        m.fit(fit_part[FEATURES], fit_part[TARGET])
        s = get_metrics(val_part[TARGET], predict_surge(m, val_part[FEATURES]))
        tuning_rows.append({"C": C, "epsilon": eps, **s})

    tuning_df = pd.DataFrame(tuning_rows).sort_values("R2", ascending=False)
    print("\n---------------- Hyperparameter Tuning (Validation) ----------------")
    print(tuning_df.round(4).to_string(index=False))

    # 8. Save trained SVR pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(svr, MODEL_PATH)
    print(f"\nModel saved successfully to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
