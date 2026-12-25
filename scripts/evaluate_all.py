#!/usr/bin/env python3
"""Evaluate all saved models and regenerate numerical evaluation tables in docs/results/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    FEATURES,
    LINEAR_MODEL_PATH,
    RANDOM_STATE,
    RESULTS_DIR,
    SVR_MODEL_PATH,
    TARGET,
    TREE_MODEL_PATH,
)
from src.data import load_and_prepare, split_features_target, validate_dataset
from src.evaluate import (
    compute_daily_errors,
    compute_regime_errors,
    compute_svr_permutation_importance,
    run_chronological_cv,
    save_json,
    save_scores,
)
from src.metrics import get_metrics, metrics_frame, paired_win_rate
from src.models import (
    benchmark_inference,
    load_linear_model,
    load_model,
    model_file_size_kb,
    predict_surge,
)
from src.splits import time_based_split
from src.tuning import run_svr_tuning_sweep, run_tree_tuning_sweep


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved models and write tables to docs/results/.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 4-fold chronological CV.")
    args = parser.parse_args()

    df = load_and_prepare(DATA_PATH)
    validate_dataset(df)
    train, test, cut = time_based_split(df)
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)

    lr_model, _ = load_linear_model(LINEAR_MODEL_PATH)
    dt_model = load_model(TREE_MODEL_PATH)
    svr_model = load_model(SVR_MODEL_PATH)

    mean_tr = np.full(len(y_train), float(y_train.mean()))
    mean_te = np.full(len(y_test), float(y_train.mean()))

    preds_train = {
        "Mean baseline": mean_tr,
        "Linear Regression (raw)": lr_model.predict(X_train),
        "Linear Regression (clipped)": predict_surge(lr_model, X_train),
        "Decision Tree": predict_surge(dt_model, X_train),
        "SVR": predict_surge(svr_model, X_train),
    }
    preds_test = {
        "Mean baseline": mean_te,
        "Linear Regression (raw)": lr_model.predict(X_test),
        "Linear Regression (clipped)": predict_surge(lr_model, X_test),
        "Decision Tree": predict_surge(dt_model, X_test),
        "SVR": predict_surge(svr_model, X_test),
    }

    scores = {}
    for name in ["Mean baseline", "Linear Regression (raw)", "Linear Regression (clipped)", "Decision Tree", "SVR"]:
        scores[f"{name} | train"] = get_metrics(y_train, preds_train[name])
        scores[f"{name} | test"] = get_metrics(y_test, preds_test[name])

    print("=== Holdout Test-Set Metrics ===")
    print(metrics_frame({k: v for k, v in scores.items() if k.endswith("| test")})[["MSE", "RMSE", "MAE", "R2", "MAPE_pct", "Acc5_pct", "SurgeDet_pct"]].round(4).to_string())

    three_preds = {
        "Linear Regression (clipped)": preds_test["Linear Regression (clipped)"],
        "Decision Tree": preds_test["Decision Tree"],
        "SVR (RBF)": preds_test["SVR"],
    }

    regime_df = compute_regime_errors(test, y_test, three_preds)
    daily_df = compute_daily_errors(test, y_test, three_preds)
    svr_perm = compute_svr_permutation_importance(svr_model, X_test, y_test, sample_size=2500)
    svr_tuning = run_svr_tuning_sweep(train, sample_rows=8000, random_state=RANDOM_STATE)
    tree_tuning = run_tree_tuning_sweep(train)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_scores(scores, "model_scores.csv")
    regime_df.to_csv(RESULTS_DIR / "regime_errors.csv", index=False)
    daily_df.to_csv(RESULTS_DIR / "daily_errors.csv", index=False)
    svr_tuning.to_csv(RESULTS_DIR / "tuning_svr.csv", index=False)
    tree_tuning.to_csv(RESULTS_DIR / "tuning_tree.csv", index=False)

    if not args.skip_cv:
        print("\nRunning 4-fold chronological CV across all three models...")
        cv_df = run_chronological_cv(df, n_splits=4, svr_sample_rows=8000)
        cv_df.to_csv(RESULTS_DIR / "chronological_cv.csv", index=False)
        print(cv_df[["Fold", "Model", "Val_Rows", "R2", "RMSE", "MAE", "Acc5_pct"]].to_string(index=False))

    win_rates = {
        "DT_beats_SVR_pct": round(paired_win_rate(y_test, preds_test["Decision Tree"], preds_test["SVR"]), 2),
        "DT_beats_LR_pct": round(paired_win_rate(y_test, preds_test["Decision Tree"], preds_test["Linear Regression (clipped)"]), 2),
        "SVR_beats_LR_pct": round(paired_win_rate(y_test, preds_test["SVR"], preds_test["Linear Regression (clipped)"]), 2),
        "SVR_beats_DT_pct": round(paired_win_rate(y_test, preds_test["SVR"], preds_test["Decision Tree"]), 2),
    }
    print("\nPaired error win rates (test set):", win_rates)

    inf_lr = benchmark_inference(lr_model, X_test)
    inf_dt = benchmark_inference(dt_model, X_test)
    inf_svr = benchmark_inference(svr_model, X_test)
    print(f"\nLatency | LR: {inf_lr} | DT: {inf_dt} | SVR: {inf_svr}")
    print(f"Model sizes (KB) | LR: {model_file_size_kb(LINEAR_MODEL_PATH)} | DT: {model_file_size_kb(TREE_MODEL_PATH)} | SVR: {model_file_size_kb(SVR_MODEL_PATH)}")
    print(f"SVR permutation importance (R² drop): {svr_perm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
