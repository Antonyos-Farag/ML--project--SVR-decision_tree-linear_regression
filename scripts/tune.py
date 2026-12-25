#!/usr/bin/env python3
"""Run hyperparameter tuning sweeps for SVR (C x epsilon) and Decision Tree (max_depth x min_samples_leaf)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_PATH, FAST_MODE_ROWS, RESULTS_DIR
from src.data import load_and_prepare
from src.splits import time_based_split
from src.tuning import run_svr_tuning_sweep, run_tree_tuning_sweep


def main() -> int:
    df = load_and_prepare(DATA_PATH)
    train, _, _ = time_based_split(df)

    print("=== SVR (C × epsilon) Validation Sweep ===")
    svr_df = run_svr_tuning_sweep(train, sample_rows=FAST_MODE_ROWS)
    print(svr_df[["C", "epsilon", "MSE", "RMSE", "MAE", "R2", "Acc5_pct"]].round(4).to_string(index=False))

    print("\n=== Decision Tree (max_depth × min_samples_leaf) Validation Sweep ===")
    tree_df = run_tree_tuning_sweep(train)
    print(tree_df[["max_depth", "min_samples_leaf", "n_leaves", "train_R2", "val_R2", "val_RMSE", "overfit_gap"]].round(4).to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    svr_df.to_csv(RESULTS_DIR / "tuning_svr.csv", index=False)
    tree_df.to_csv(RESULTS_DIR / "tuning_tree.csv", index=False)
    print(f"\nSaved tuning tables to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
