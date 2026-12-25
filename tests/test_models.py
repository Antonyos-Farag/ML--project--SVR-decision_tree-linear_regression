"""Tests for all three trained models, inference, saved results, plots, and screenshots."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    IMAGES_DIR,
    LINEAR_MODEL_PATH,
    MODEL_SPECS,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
    SVR_MODEL_PATH,
    TREE_MODEL_PATH,
)
from src.data import build_feature_row
from src.models import load_linear_model, load_model, predict_surge

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_all_three_trained_model_artifacts_exist():
    for path in (LINEAR_MODEL_PATH, TREE_MODEL_PATH, SVR_MODEL_PATH):
        assert path.exists(), f"Missing trained model artifact: {path}"


def test_all_three_models_predict_valid_surge_multipliers():
    lr_model, lr_feats = load_linear_model(LINEAR_MODEL_PATH)
    dt_model = load_model(TREE_MODEL_PATH)
    svr_model = load_model(SVR_MODEL_PATH)

    assert lr_feats == FEATURES

    X_rainy = build_feature_row(demand=18, supply=10, temp_c=13.0, rain=1, is_weekend=0)
    preds = {
        "linear": float(predict_surge(lr_model, X_rainy)[0]),
        "tree": float(predict_surge(dt_model, X_rainy)[0]),
        "svr": float(predict_surge(svr_model, X_rainy)[0]),
    }
    for name, val in preds.items():
        assert 1.0 <= val <= 2.5, f"{name} produced unexpected surge multiplier: {val}"
    # All three models should agree closely on an in-distribution rainy rush hour
    assert abs(preds["tree"] - preds["svr"]) < 0.15
    assert abs(preds["tree"] - preds["linear"]) < 0.25


def test_decision_tree_wins_on_saved_model_scores():
    scores = pd.read_csv(RESULTS_DIR / "model_scores.csv", index_col=0)
    dt_r2 = float(scores.loc["Decision Tree | test", "R2"])
    svr_r2 = float(scores.loc["SVR | test", "R2"])
    lr_r2 = float(scores.loc["Linear Regression (clipped) | test", "R2"])

    assert dt_r2 > svr_r2 > lr_r2 > 0.85
    assert dt_r2 > 0.97


def test_expected_result_tables_exist():
    expected_csvs = [
        "model_scores.csv",
        "efficiency_benchmark.csv",
        "regime_errors.csv",
        "daily_errors.csv",
        "tuning_svr.csv",
        "tuning_tree.csv",
        "chronological_cv.csv",
    ]
    for name in expected_csvs:
        path = RESULTS_DIR / name
        assert path.exists(), f"Missing result file: {path}"
        assert len(pd.read_csv(path)) > 0
    assert (RESULTS_DIR / "evaluation_summary.json").exists()


def test_all_figures_and_live_screenshots_exist():
    expected_figs = [
        "fig01_surge_concept.png",
        "fig02_system_architecture.png",
        "fig03_eda_overview.png",
        "fig04_demand_supply_vs_surge.png",
        "fig05_chronological_split.png",
        "fig06_linear_regression_theory_and_weights.png",
        "fig07_decision_tree_theory_and_splits.png",
        "fig08_svr_epsilon_tube.png",
        "fig09_svr_tuning_heatmap.png",
        "fig09b_decision_tree_tuning.png",
        "fig_bar_linear_regression.png",
        "fig_bar_decision_tree.png",
        "fig_bar_svr.png",
        "fig10_model_comparison_bars.png",
        "fig11_predicted_vs_actual.png",
        "fig12_residual_distributions.png",
        "fig13_feature_importance_comparison.png",
        "fig14_temporal_stability_and_surge_detection.png",
        "fig15_flask_architecture.png",
        "fig16_learned_surge_curves.png",
        "fig17_accuracy_vs_efficiency_tradeoff.png",
    ]
    for name in expected_figs:
        assert (IMAGES_DIR / name).exists(), f"Missing figure: {name}"

    expected_shots = [
        "gui_light_mode.png",
        "gui_dark_mode.png",
        "gui_view_code.png",
        "gui_extrapolation_warning.png",
    ]
    for name in expected_shots:
        path = SCREENSHOTS_DIR / name
        assert path.exists(), f"Missing screenshot: {name}"
        assert path.stat().st_size > 50_000


def test_standalone_model_scripts_exist_for_all_specs():
    for spec in MODEL_SPECS.values():
        assert (ROOT_DIR / "scripts" / spec["code_file"]).exists()
