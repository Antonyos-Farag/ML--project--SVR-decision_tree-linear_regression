"""Hyperparameter tuning sweeps for SVR and Decision Tree Regression.

Both sweeps evaluate exclusively on an inner chronological validation slice
carved from the training period (last 20% of training hours), keeping the
held-out test set completely untouched during model selection.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    RANDOM_STATE,
    TARGET,
    TREE_TUNING_GRID,
    TUNING_GRID,
)
from src.metrics import get_metrics
from src.models import build_decision_tree, build_svr_pipeline, predict_surge
from src.splits import sample_fit_rows, train_val_split


def run_svr_tuning_sweep(
    train: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
    grid: dict | None = None,
    sample_rows: int = 8_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run the C x epsilon grid for SVR on inner chronological validation."""
    features = features or FEATURES
    grid = grid or TUNING_GRID

    fit_part, val_part, _ = train_val_split(train)
    fit_sample = sample_fit_rows(fit_part, n=sample_rows, random_state=random_state)

    rows = []
    for C, eps in product(grid["C"], grid["epsilon"]):
        model = build_svr_pipeline(C=C, epsilon=eps)
        model.fit(fit_sample[features], fit_sample[target])
        preds = predict_surge(model, val_part[features])
        scores = get_metrics(val_part[target], preds)
        rows.append(
            {
                "C": float(C),
                "epsilon": float(eps),
                "n_support_vectors": int(len(model.named_steps["svr"].support_)),
                **scores,
            }
        )

    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)


def run_tuning_sweep(
    train: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
    grid: dict | None = None,
    sample_rows: int = 8_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Backward-compatible alias for SVR tuning sweep."""
    return run_svr_tuning_sweep(
        train=train,
        features=features,
        target=target,
        grid=grid,
        sample_rows=sample_rows,
        random_state=random_state,
    )


def run_tree_tuning_sweep(
    train: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
    grid: dict | None = None,
) -> pd.DataFrame:
    """Run max_depth x min_samples_leaf sensitivity sweep for Decision Tree on inner validation."""
    features = features or FEATURES
    grid = grid or TREE_TUNING_GRID

    fit_part, val_part, _ = train_val_split(train)

    rows = []
    for depth, min_leaf in product(grid["max_depth"], grid["min_samples_leaf"]):
        model = build_decision_tree(max_depth=depth, min_samples_leaf=min_leaf, random_state=42)
        model.fit(fit_part[features], fit_part[target])
        val_preds = model.predict(val_part[features])
        tr_preds = model.predict(fit_part[features])
        val_scores = get_metrics(val_part[target], val_preds)
        tr_scores = get_metrics(fit_part[target], tr_preds)
        rows.append(
            {
                "max_depth": "None" if depth is None else int(depth),
                "min_samples_leaf": int(min_leaf),
                "actual_depth": int(model.get_depth()),
                "n_leaves": int(model.get_n_leaves()),
                "train_R2": tr_scores["R2"],
                "val_R2": val_scores["R2"],
                "val_RMSE": val_scores["RMSE"],
                "val_MAE": val_scores["MAE"],
                "val_MSE": val_scores["MSE"],
                "val_Acc5_pct": val_scores["Acc5_pct"],
                "overfit_gap": tr_scores["R2"] - val_scores["R2"],
            }
        )

    return pd.DataFrame(rows).sort_values("val_R2", ascending=False).reset_index(drop=True)
