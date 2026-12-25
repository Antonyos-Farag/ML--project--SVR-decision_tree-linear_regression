#!/usr/bin/env python3
"""Standalone Decision Tree Regression training and evaluation script.

Loads `data/pricing_dataset.csv`, engineers six predictive features, splits the
data chronologically (80% train / 20% test), trains a regularized CART
DecisionTreeRegressor (`max_depth=8`, `min_samples_leaf=20`), evaluates test
performance and feature importances, and saves the model to:
    models/decision_tree_surge_model.joblib
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "pricing_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "decision_tree_surge_model.joblib"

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
    # 1. Load and filter to the dense January 2023 period
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= "2023-01-01"].copy()

    # 2. Feature engineering (trees are invariant to monotonic scaling, so no scaler is required)
    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # 3. Chronological train/test split (first 80% of unique hours -> train)
    hours = np.sort(df["timestamp"].unique())
    cut = hours[int(len(hours) * 0.8)]
    train = df[df["timestamp"] < cut]
    test = df[df["timestamp"] >= cut]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # 4. Train regularized CART Decision Tree Regressor
    tree_model = DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
    )
    tree_model.fit(X_train, y_train)

    # 5. Evaluate on both training and unseen chronological test set
    y_train_pred = tree_model.predict(X_train)
    y_test_pred = tree_model.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_test_pred)
    acc_5pct = (np.abs((y_test - y_test_pred) / y_test) <= 0.05).mean() * 100

    print("---------------- Model Evaluation ----------------")
    print(f"Tree structure : depth={tree_model.get_depth()}, nodes={tree_model.tree_.node_count}, leaves={tree_model.get_n_leaves()}")
    print(f"Train R²       : {train_r2:.4f}")
    print(f"Test  R²       : {test_r2:.4f}  (gap = {train_r2 - test_r2:+.4f})")
    print(f"Test  MSE      : {mse:.6f}")
    print(f"Test  RMSE     : {rmse:.4f}")
    print(f"Test  MAE      : {mae:.4f}")
    print(f"Within ±5%     : {acc_5pct:.2f}%")

    print("\n---------------- Feature Importances ----------------")
    for feature, imp in sorted(zip(FEATURES, tree_model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {feature:22s}: {imp * 100:6.2f}%")

    # 6. Save the trained model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tree_model, MODEL_PATH)
    print(f"\nModel saved successfully to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
