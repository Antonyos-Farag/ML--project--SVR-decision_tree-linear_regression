"""Tests for evaluation metrics and prediction clipping."""

import numpy as np
import pytest

from src.metrics import get_metrics, paired_win_rate, regression_accuracy, surge_detection_accuracy
from src.model import build_decision_tree, build_linear_baseline, build_linear_regression, build_svr_pipeline, predict_surge


def test_get_metrics_keys():
    metrics = get_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    expected = {
        "MSE", "RMSE", "MAE", "MedAE", "MaxError",
        "R2", "AdjR2", "EVS", "MAPE_pct", "Acc5_pct", "SurgeDet_pct", "Bias",
    }
    assert set(metrics) == expected


def test_perfect_predictions_score_perfectly():
    y = np.array([1.0, 1.5, 2.0, 1.2])
    metrics = get_metrics(y, y)
    assert metrics["MSE"] == pytest.approx(0.0)
    assert metrics["MAE"] == pytest.approx(0.0)
    assert metrics["MedAE"] == pytest.approx(0.0)
    assert metrics["MaxError"] == pytest.approx(0.0)
    assert metrics["R2"] == pytest.approx(1.0)
    assert metrics["AdjR2"] == pytest.approx(1.0)
    assert metrics["EVS"] == pytest.approx(1.0)
    assert metrics["MAPE_pct"] == pytest.approx(0.0)
    assert metrics["Acc5_pct"] == pytest.approx(100.0)
    assert metrics["SurgeDet_pct"] == pytest.approx(100.0)
    assert metrics["Bias"] == pytest.approx(0.0)


def test_rmse_is_sqrt_of_mse():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])
    metrics = get_metrics(y_true, y_pred)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(metrics["MSE"]))


def test_regression_accuracy_all_within_tolerance():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_accuracy(y, y, tolerance=0.05) == pytest.approx(1.0)


def test_regression_accuracy_counts_relative_errors():
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.0, 3.0])  # second row is 50% off
    assert regression_accuracy(y_true, y_pred, tolerance=0.05) == pytest.approx(0.5)


def test_surge_detection_accuracy():
    y_true = np.array([1.0, 1.0, 1.3, 1.6])
    y_pred = np.array([1.02, 1.15, 1.25, 1.65])
    assert surge_detection_accuracy(y_true, y_pred, threshold=1.05) == pytest.approx(0.75)


def test_paired_win_rate():
    y_true = np.array([1.0, 1.0, 1.0, 1.0])
    pred_a = np.array([1.01, 1.01, 1.10, 1.10])
    pred_b = np.array([1.05, 1.05, 1.05, 1.05])
    assert paired_win_rate(y_true, pred_a, pred_b) == pytest.approx(50.0)


def test_predict_surge_never_goes_below_one():
    model = build_linear_baseline()
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([-5.0, -4.0, -3.0])
    model.fit(X, y)
    predictions = predict_surge(model, X)
    assert (predictions >= 1.0).all()


def test_pipeline_has_scaler_then_svr():
    pipeline = build_svr_pipeline()
    assert list(pipeline.named_steps) == ["scaler", "svr"]
    assert pipeline.named_steps["svr"].kernel == "rbf"


def test_svr_hyperparameters_match_config():
    svr = build_svr_pipeline().named_steps["svr"]
    assert svr.C == 1.0
    assert svr.epsilon == 0.02
    assert svr.gamma == "scale"


def test_tree_hyperparameters_match_config():
    dt = build_decision_tree()
    assert dt.max_depth == 8
    assert dt.min_samples_leaf == 20


def test_linear_regression_builder():
    lr = build_linear_regression()
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.5, 2.0])
    lr.fit(X, y)
    assert len(lr.coef_) == 1


def test_overrides_apply():
    svr = build_svr_pipeline(C=5.0, epsilon=0.01).named_steps["svr"]
    assert svr.C == 5.0
    assert svr.epsilon == 0.01
    dt = build_decision_tree(max_depth=5, min_samples_leaf=10)
    assert dt.max_depth == 5
    assert dt.min_samples_leaf == 10
