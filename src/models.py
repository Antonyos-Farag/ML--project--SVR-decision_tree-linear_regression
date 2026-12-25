"""Model construction, training, prediction clipping, and persistence.

Supports all three regression algorithms evaluated in this repository:
    1. Linear Regression (`linear_regression_model.pkl`)
    2. Decision Tree Regression (`decision_tree_surge_model.joblib`)
    3. Support Vector Regression with RBF kernel (`svr_demand_surge_model.joblib`)
plus the naive Mean baseline.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    FEATURES,
    LINEAR_MODEL_PATH,
    MIN_SURGE,
    SVR_MODEL_PATH,
    SVR_PARAMS,
    TREE_MODEL_PATH,
    TREE_PARAMS,
)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_mean_baseline() -> DummyRegressor:
    """Naive mean predictor (predicts y_train.mean() for every row)."""
    return DummyRegressor(strategy="mean")


def build_linear_regression() -> LinearRegression:
    """Ordinary Least Squares Linear Regression (unscaled, interpretable coefficients)."""
    return LinearRegression()


def build_linear_baseline() -> Pipeline:
    """Scaled Linear Regression pipeline (kept for baseline comparisons)."""
    return Pipeline([("scaler", StandardScaler()), ("lin", LinearRegression())])


def build_decision_tree(**overrides) -> DecisionTreeRegressor:
    """Regularized CART Decision Tree Regressor."""
    params = {**TREE_PARAMS, **overrides}
    return DecisionTreeRegressor(**params)


def build_svr_pipeline(**overrides) -> Pipeline:
    """StandardScaler -> SVR(RBF) pipeline.

    Scaling inside the Pipeline guarantees zero data leakage during fitting and
    identical standardization at inference time.
    """
    params = {**SVR_PARAMS, **overrides}
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(**params)),
        ]
    )


# ---------------------------------------------------------------------------
# Fitting & prediction
# ---------------------------------------------------------------------------
def fit_model(model, X, y, verbose: bool = True) -> tuple[object, float]:
    """Fit any estimator and return (fitted_model, elapsed_seconds)."""
    t0 = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"Trained {model.__class__.__name__} on {len(X):,} rows in {elapsed:.3f}s")
    return model, elapsed


def predict_surge(model, X, min_surge: float = MIN_SURGE) -> np.ndarray:
    """Predict surge multiplier and clip to the valid domain [1.0, +inf)."""
    preds = model.predict(X)
    return np.clip(preds, min_surge, None)


def benchmark_inference(model, X_batch: pd.DataFrame | np.ndarray, n_single: int = 200) -> dict[str, float]:
    """Measure single-row latency (ms) and batch prediction latency (ms)."""
    X_single = X_batch.iloc[[0]] if hasattr(X_batch, "iloc") else X_batch[:1]
    # Warmup
    model.predict(X_single)

    t0 = time.perf_counter()
    for _ in range(n_single):
        model.predict(X_single)
    single_ms = (time.perf_counter() - t0) / n_single * 1000.0

    t0 = time.perf_counter()
    model.predict(X_batch)
    batch_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "single_row_ms": round(single_ms, 4),
        "batch_ms": round(batch_ms, 3),
    }


# ---------------------------------------------------------------------------
# Persistence (unified save/load helpers)
# ---------------------------------------------------------------------------
def save_linear_model(model: LinearRegression, path: str | Path = LINEAR_MODEL_PATH, features: list[str] | None = None) -> Path:
    """Save LinearRegression with its feature list as a dictionary bundle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(features or FEATURES)}, path)
    return path


def load_linear_model(path: str | Path = LINEAR_MODEL_PATH) -> tuple[LinearRegression, list[str]]:
    """Load LinearRegression bundle and return (model, features)."""
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"], list(bundle.get("features", FEATURES))
    return bundle, list(getattr(bundle, "feature_names_in_", FEATURES))


def save_model(model, path: str | Path) -> Path:
    """Persist any fitted scikit-learn model or pipeline via joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str | Path = SVR_MODEL_PATH):
    """Load a previously saved model or pipeline from disk."""
    return joblib.load(path)


def model_file_size_kb(path: str | Path) -> float:
    """Return artifact file size in kilobytes."""
    return round(os.path.getsize(path) / 1024.0, 2)
