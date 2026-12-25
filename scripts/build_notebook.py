#!/usr/bin/env python3
"""Build the end-to-end 3-model comparison Jupyter notebook.

Produces `notebooks/surge_pricing_ml_comparison.ipynb` comparing Linear Regression,
Decision Tree (CART), and SVR (RBF Kernel) on `data/pricing_dataset.csv`.

Run:
    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/surge_pricing_ml_comparison.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path


def to_source(text: str) -> list[str]:
    """Convert a triple-quoted string into nbformat's line list."""
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md(text: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": to_source(text)}


def code(text: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_source(text),
    }


CELLS = [
    md("""
# Urban Ride-Hailing Surge Pricing: 3-Model Machine Learning Benchmark

**Comparing Linear Regression, Decision Tree (CART), and Support Vector Regression (RBF-SVR)**

This self-contained English notebook benchmarks three regression algorithms on `data/pricing_dataset.csv` (`71,499` clean hourly zone observations from January 2023) using a strict **chronological 80/20 split** to prevent temporal leakage.

| Model | Test R² | Test RMSE | Test MAE | Acc@5% | Train Time | Batch Inference | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **Decision Tree (`depth=8, leaf=20`)** | **0.9739** | **0.0238** | **0.0183** | 97.18% | **0.072 s** | **1.26 ms** | **🥇 Overall Winner** |
| **SVR (RBF, `C=1, ε=0.02`)** | 0.9724 | 0.0245 | 0.0196 | **97.49%** | 241.65 s | 7,081 ms | 🥈 Smoothest Curve |
| **Linear Regression (clipped ≥ 1.0)** | 0.8919 | 0.0484 | 0.0376 | 72.79% | **0.008 s** | **0.70 ms** | 🥉 Fast Baseline |

*Full mathematical derivations, code walkthroughs, pros/cons, and live Flask GUI screenshots are documented in `docs/ALGORITHMS_DEEP_DIVE.md` and `README.md`.*
""", "intro-title"),
    md("""
## 1. Environment & Project Setup

Ensure the repository root is importable regardless of where Jupyter was started.
""", "sec-1-md"),
    code("""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "src").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"Project root: {PROJECT_ROOT}")
""", "setup-root"),
    code("""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_PATH,
    FEATURES,
    LINEAR_MODEL_PATH,
    PALETTE,
    SVR_MODEL_PATH,
    TARGET,
    TREE_MODEL_PATH,
)
from src.data import build_feature_row, dataset_summary, load_and_prepare, load_raw_data, split_features_target, validate_dataset
from src.metrics import get_metrics, paired_win_rate
from src.models import load_linear_model, load_model, predict_surge
from src.splits import time_based_split

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)

df_raw = load_raw_data(DATA_PATH)
df = load_and_prepare(DATA_PATH)
validate_dataset(df)
summary = dataset_summary(df_raw, df)

print(f"Raw rows: {summary['raw_rows']:,} -> Clean rows (>= 2023-01-01): {summary['clean_rows']:,} (removed {summary['removed_legacy_rows']} legacy rows)")
print(f"Unique zones: {summary['unique_zones']} | Hours: {summary['unique_hours']} ({summary['start_timestamp']} -> {summary['end_timestamp']})")
print(f"Target mean: {summary['target_mean']:.4f} | std: {summary['target_std']:.4f} | exact 1.0: {summary['pct_exactly_one']:.2f}% | max: {summary['target_max']:.4f}")
df.head()
""", "load-data"),
    md("""
## 2. Exploratory Data Analysis (EDA)

Only **January 2023** is a continuous hourly panel (`35` stray rows from 2008/2022 are filtered out). Let us inspect target skewness, rainfall impact, and feature correlations.
""", "sec-2-md"),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# Panel A: Target distribution
axes[0].hist(df[TARGET], bins=55, color=PALETTE["svr"], edgecolor="white", alpha=0.9)
axes[0].axvline(1.0, color=PALETTE["danger"], linestyle="--", lw=1.4, label="Base fare (1.0x)")
axes[0].set_title("Surge Multiplier Distribution")
axes[0].set_xlabel("Surge Multiplier")
axes[0].set_ylabel("Count")
axes[0].legend()

# Panel B: Clear vs Rainy surge boxplot
data_clear = df.loc[df["rain"] == 0, TARGET]
data_rain = df.loc[df["rain"] == 1, TARGET]
bp = axes[1].boxplot([data_clear, data_rain], tick_labels=["Clear (rain=0)", "Rainy (rain=1)"], patch_artist=True)
bp["boxes"][0].set_facecolor(PALETTE["clear"])
bp["boxes"][1].set_facecolor(PALETTE["rain"])
axes[1].set_title("Surge by Weather Condition")
axes[1].set_ylabel("Surge Multiplier")

# Panel C: Demand/supply ratio vs Surge (sample)
sample = df.sample(8000, random_state=0)
for r_val, lbl, col in [(0, "Clear", PALETTE["clear"]), (1, "Rainy", PALETTE["rain"])]:
    sub = sample[sample["rain"] == r_val]
    axes[2].scatter(sub["demand_supply_ratio"], sub[TARGET], s=8, alpha=0.3, color=col, label=lbl)
axes[2].set_xlim(0, 2.0)
axes[2].set_title("Demand/Supply Ratio vs. Surge")
axes[2].set_xlabel("Demand / Supply Ratio")
axes[2].set_ylabel("Surge Multiplier")
axes[2].legend()

plt.tight_layout()
plt.show()

corr = df[FEATURES + ["demand", "supply", TARGET]].corr()[TARGET].drop(TARGET).sort_values(ascending=False)
print("Pearson correlation with surge_multiplier_noisy:")
print(corr.round(4))
""", "eda-plots"),
    md("""
## 3. Leak-Free Chronological Train / Test Split

To avoid future-data leakage across adjacent hours in the same city, we split strictly on **unique chronological hours** at the 80th percentile (`2023-01-25 20:00:00`):
- **Training set (`57,418` rows):** `2023-01-01 00:00` → `2023-01-25 19:00`
- **Holdout Test set (`14,081` rows):** `2023-01-25 20:00` → `2023-02-01 00:00`
""", "sec-3-md"),
    code("""
train_df, test_df, cutoff = time_based_split(df, test_size=0.2)
X_train, y_train = split_features_target(train_df)
X_test, y_test = split_features_target(test_df)

print(f"Split cutoff : {cutoff}")
print(f"Train set    : {X_train.shape[0]:,} rows ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()})")
print(f"Holdout Test : {X_test.shape[0]:,} rows ({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})")
assert train_df["timestamp"].max() < test_df["timestamp"].min(), "Temporal leakage detected!"
""", "chrono-split"),
    md("""
## 4. The Three Models: Theory, Code & Trained Artifacts

All three models share the exact same 6 features (`demand_supply_ratio`, `rain`, `temp_c`, `log_demand`, `log_supply`, `is_weekend`) and apply physical domain floor clipping (`max(1.0, y_hat)`).

For fast interactive execution inside this notebook, we load the pre-trained models already fitted on all `57,418` chronological training rows (SVR takes ~242 s to retrain from scratch; run `python scripts/train_all.py` to retrain all three from zero).

### 4.1 Linear Regression (Ordinary Least Squares + Floor Clip ≥ 1.0)
- **Math:** Minimizes $\frac{1}{2n}\|\mathbf{X}\boldsymbol{\beta} - \mathbf{y}\|_2^2$ via SVD $\implies \hat{\boldsymbol{\beta}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, then clips $\hat{y} = \max(1.0, \mathbf{x}^\top\hat{\boldsymbol{\beta}})$.
""", "sec-4-1-md"),
    code("""
lr_model, lr_features = load_linear_model(LINEAR_MODEL_PATH)
print(f"Features   : {lr_features}")
print(f"Intercept  : {lr_model.intercept_:+.5f}")
coef_df = pd.DataFrame({"Feature": FEATURES, "Coefficient": lr_model.coef_}).sort_values("Coefficient", key=abs, ascending=False)
print(coef_df.to_string(index=False))
""", "inspect-lr"),
    md("""
### 4.2 Decision Tree Regression (CART, `max_depth=8, min_samples_leaf=20`) — 🥇 Winner
- **Math:** Recursively partitions feature space minimizing weighted MSE impurity $\frac{N_L}{N_m}H(R_L) + \frac{N_R}{N_m}H(R_R)$, predicting leaf sample means $\bar{y}_m$ with depth and leaf-size regularization.
""", "sec-4-2-md"),
    code("""
dt_model = load_model(TREE_MODEL_PATH)
print(f"Tree depth: {dt_model.get_depth()} | Total nodes: {dt_model.tree_.node_count} | Leaves: {dt_model.get_n_leaves()}")
imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": dt_model.feature_importances_}).sort_values("Importance", ascending=False)
print(imp_df.to_string(index=False))
""", "inspect-dt"),
    md("""
### 4.3 Support Vector Regression (RBF Kernel, `C=1.0, epsilon=0.02, gamma="scale"`)
- **Math:** Fits a smooth surface inside an $\epsilon$-insensitive tube over standardized features via $f(x) = \sum_{i \in \text{SV}} (\alpha_i - \alpha_i^*)\exp(-\gamma\|x_i - x\|_2^2) + b$.
""", "sec-4-3-md"),
    code("""
svr_model = load_model(SVR_MODEL_PATH)
print(f"Pipeline steps : {[name for name, _ in svr_model.steps]}")
print(f"SVR parameters : {svr_model.named_steps['svr'].get_params()}")
print(f"Support vectors: {svr_model.named_steps['svr'].support_.size:,} ({svr_model.named_steps['svr'].support_.size / len(X_train):.1%} of training rows)")
""", "inspect-svr"),
    md("""
## 5. Holdout Evaluation & Complete Model Leaderboard
""", "sec-5-md"),
    code("""
preds = {
    "Linear Regression": predict_surge(lr_model, X_test),
    "Decision Tree": predict_surge(dt_model, X_test),
    "SVR (RBF)": predict_surge(svr_model, X_test),
}

rows = []
for name, yhat in preds.items():
    m = get_metrics(y_test, yhat)
    rows.append({
        "Model": name,
        "R2": round(m["R2"], 4),
        "RMSE": round(m["RMSE"], 4),
        "MAE": round(m["MAE"], 4),
        "MedAE": round(m["MedAE"], 4),
        "MaxErr": round(m["MaxError"], 4),
        "MAPE_%": round(m["MAPE_pct"], 2),
        "Acc@5%": round(m["Acc5_pct"], 2),
        "SurgeDet_%": round(m["SurgeDet_pct"], 2),
        "Bias": round(m["Bias"], 5),
    })

leaderboard = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
leaderboard
""", "eval-leaderboard"),
    code("""
# Paired head-to-head win rates on the 14,081 unseen test rows
print(f"Decision Tree beats SVR              : {paired_win_rate(y_test, preds['Decision Tree'], preds['SVR (RBF)']):.2f}%")
print(f"SVR beats Decision Tree              : {paired_win_rate(y_test, preds['SVR (RBF)'], preds['Decision Tree']):.2f}%")
print(f"Decision Tree beats Linear Regression: {paired_win_rate(y_test, preds['Decision Tree'], preds['Linear Regression']):.2f}%")
print(f"SVR beats Linear Regression          : {paired_win_rate(y_test, preds['SVR (RBF)'], preds['Linear Regression']):.2f}%")

# Visual comparison of R2, RMSE, and Acc@5%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
models_ord = ["Decision Tree", "SVR (RBF)", "Linear Regression"]
colors = [PALETTE["tree"], PALETTE["svr"], PALETTE["linear"]]

for ax, col, title, fmt in [
    (axes[0], "R2", "Test R² (Higher is Better)", ".4f"),
    (axes[1], "RMSE", "Test RMSE (Lower is Better)", ".4f"),
    (axes[2], "Acc@5%", "Accuracy Within ±5% (%)", ".2f"),
]:
    vals = [leaderboard.loc[leaderboard["Model"] == m, col].values[0] for m in models_ord]
    bars = ax.bar(models_ord, vals, color=colors, edgecolor="white", width=0.55)
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, format(v, fmt), ha="center", fontweight="bold")
    ax.tick_params(axis="x", rotation=12)

plt.tight_layout()
plt.show()
""", "eval-plots"),
    md("""
## 6. Chronological Cross-Validation, Regime Errors & Efficiency

Let us inspect the full precomputed diagnostic tables generated by `scripts/evaluate_all.py` and saved in `docs/results/`.
""", "sec-6-md"),
    code("""
cv_df = pd.read_csv(PROJECT_ROOT / "docs/results/chronological_cv.csv")
eff_df = pd.read_csv(PROJECT_ROOT / "docs/results/efficiency_benchmark.csv")
reg_df = pd.read_csv(PROJECT_ROOT / "docs/results/regime_errors.csv")

print("=== 4-Fold Chronological CV Summary (Mean ± Std across 4 expanding folds) ===")
print(cv_df.groupby("Model")[["R2", "RMSE", "MAE", "Acc5_pct"]].agg(["mean", "std"]).round(4))

print("\\n=== Computational Efficiency Benchmark ===")
print(eff_df.to_string(index=False))

print("\\n=== Subgroup & Demand/Supply Ratio Regime RMSE ===")
print(reg_df.pivot_table(index=["Dimension", "Regime", "Count"], columns="Model", values="RMSE").round(4))
""", "diagnostics-tables"),
    md("""
## 7. Live 3-Model Inference Demo & Extrapolation Safety Check

Compare all three models on realistic in-distribution scenarios and on an extreme out-of-distribution scenario (`demand=45, supply=6`) where Linear Regression explodes linearly!
""", "sec-7-md"),
    code("""
scenarios = [
    ("Rainy rush hour (in-dist)",     18, 10, 13.0, 1, 0),
    ("Weekend peak (in-dist)",        14,  8, 20.0, 0, 1),
    ("Quiet midday (in-dist)",         5, 14, 22.0, 0, 0),
    ("Extreme surge (OUT-OF-DIST!)",  45,  6, 13.0, 0, 0),
]

for label, d, s, t, r, w in scenarios:
    X_row = build_feature_row(d, s, t, r, w)
    p_lr = predict_surge(lr_model, X_row)[0]
    p_dt = predict_surge(dt_model, X_row)[0]
    p_svr = predict_surge(svr_model, X_row)[0]
    ratio = d / s
    print(f"{label:30s} | ratio={ratio:4.2f} -> LR={p_lr:.3f}x | DT={p_dt:.3f}x | SVR={p_svr:.3f}x")
""", "inference-demo"),
    md("""
## 8. Final Conclusion

1. **Decision Tree (`max_depth=8, min_samples_leaf=20`) is the best overall model**: highest Test R² (`0.9739`), lowest RMSE (`0.0238`) and MAE (`0.0183`), #1 in all 4 chronological CV folds, beats SVR on `58.38%` of test rows, trains **3,375× faster**, predicts batches **5,600× faster**, uses **40× less memory**, and yields auditable `if/then` rules.
2. **SVR (RBF) is a strong #2 choice** when a strictly smooth, differentiable surge curve without discrete tree steps is preferred and dataset size is manageable.
3. **Linear Regression is an essential transparent baseline** (`R² = 0.8919` after floor clipping) that proves nonlinearity is essential — and illustrates why live GUIs should include extrapolation warnings for out-of-distribution inputs.
""", "sec-8-md"),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parents[1] / "notebooks" / "surge_pricing_ml_comparison.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {out} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
