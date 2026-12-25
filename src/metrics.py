"""Regression evaluation metrics used across all models in this project.

Metrics computed for every model:
    - MSE      : Mean Squared Error (penalizes large errors heavily; lower is better)
    - RMSE     : Root Mean Squared Error (same unit as surge multiplier; lower is better)
    - MAE      : Mean Absolute Error (typical absolute error; robust to outliers; lower is better)
    - MedAE    : Median Absolute Error (50th percentile residual magnitude)
    - MaxError : Worst single absolute residual on the evaluated split
    - R2       : Coefficient of Determination (share of variance explained; higher is better)
    - MAPE     : Mean Absolute Percentage Error in % (lower is better)
    - Acc5     : Percentage of predictions within +/- 5% relative error (higher is better)
    - SurgeDet : Binary classification accuracy for detecting surge hours (y > 1.05)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    max_error,
    r2_score,
)

from src.config import ACCURACY_TOLERANCE, SURGE_THRESHOLD


def regression_accuracy(y_true, y_pred, tolerance: float = ACCURACY_TOLERANCE) -> float:
    """Fraction of predictions whose relative error |y - y_hat| / y <= tolerance."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel_err = np.abs((y_true - y_pred) / y_true)
    return float((rel_err <= tolerance).mean())


def surge_detection_accuracy(y_true, y_pred, threshold: float = SURGE_THRESHOLD) -> float:
    """Binary accuracy of detecting surge hours (multiplier > 1.05)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(((y_true > threshold) == (y_pred > threshold)).mean())


def get_metrics(y_true, y_pred) -> dict[str, float]:
    """Return the full suite of regression and business metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true_arr, y_pred_arr)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    med_ae = float(median_absolute_error(y_true_arr, y_pred_arr))
    mx_err = float(max_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    adj_r2 = float(
        1.0 - (1.0 - r2) * (len(y_true_arr) - 1) / max(len(y_true_arr) - 6 - 1, 1)
    )
    evs = float(explained_variance_score(y_true_arr, y_pred_arr))
    mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0)
    acc5 = float(regression_accuracy(y_true_arr, y_pred_arr, ACCURACY_TOLERANCE) * 100.0)
    surge_det = float(surge_detection_accuracy(y_true_arr, y_pred_arr, SURGE_THRESHOLD) * 100.0)
    bias = float(np.mean(y_true_arr - y_pred_arr))

    return {
        "MSE": float(mse),
        "RMSE": rmse,
        "MAE": mae,
        "MedAE": med_ae,
        "MaxError": mx_err,
        "R2": r2,
        "AdjR2": adj_r2,
        "EVS": evs,
        "MAPE_pct": mape,
        "Acc5_pct": acc5,
        "SurgeDet_pct": surge_det,
        "Bias": bias,
    }


def metrics_frame(scores: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Convert a {model_label: metrics_dict} mapping into a tidy DataFrame."""
    return pd.DataFrame(scores).T


def paired_win_rate(y_true, y_pred_a, y_pred_b) -> float:
    """Fraction of samples where model A has strictly smaller absolute error than model B."""
    y_true = np.asarray(y_true, dtype=float)
    err_a = np.abs(y_true - np.asarray(y_pred_a, dtype=float))
    err_b = np.abs(y_true - np.asarray(y_pred_b, dtype=float))
    return float((err_a < err_b).mean() * 100.0)
