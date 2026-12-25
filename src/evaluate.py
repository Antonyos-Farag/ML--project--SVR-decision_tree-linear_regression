"""Comprehensive evaluation engine and publication-grade visualization suite.

Generates every numerical table (holdout metrics, regime breakdowns, daily
stability, chronological CV, feature importances, efficiency benchmarks) and
all 20 color figures & bar charts saved under `docs/images/` and `docs/results/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless rendering

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    ACCURACY_TOLERANCE,
    FAST_MODE_ROWS,
    FEATURES,
    IMAGES_DIR,
    LINEAR_MODEL_PATH,
    MODEL_SPECS,
    PALETTE,
    RANDOM_STATE,
    RESULTS_DIR,
    SVR_MODEL_PATH,
    TARGET,
    TREE_MODEL_PATH,
    TRAINING_BOUNDS,
)
from src.metrics import get_metrics, metrics_frame, paired_win_rate
from src.models import (
    build_decision_tree,
    build_linear_regression,
    build_mean_baseline,
    build_svr_pipeline,
    fit_model,
    model_file_size_kb,
    predict_surge,
)
from src.splits import chronological_cv_splits, sample_fit_rows

# ---------------------------------------------------------------------------
# Global publication-quality Matplotlib / Seaborn styling
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 160,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelcolor": "#1E293B",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
    }
)


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ===========================================================================
# 1. Conceptual & Architecture Diagrams (Inspired by PDF Figs 1, 2, 5, 15)
# ===========================================================================
def plot_01_surge_concept(path: Path | None = None) -> Path:
    """Figure 1: Surge pricing economics concept (supply/demand & multiplier curve)."""
    path = path or IMAGES_DIR / "fig01_surge_concept.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle("The Surge Pricing Concept", fontsize=15, fontweight="bold", y=1.02, color="#0F172A")

    # (a) Supply vs Demand
    q = np.linspace(0, 10, 200)
    demand_curve = 10 - q
    supply_cap = np.full_like(q, 5.0)
    ax1.plot(q, demand_curve, color=PALETTE["rain"], lw=2.8, label="Demand curve")
    ax1.axhline(5.0, color=PALETTE["tree"], lw=2.6, linestyle="--", label="Supply capacity (drivers)")
    ax1.axvspan(0, 5, ymin=0.5, ymax=1.0, color="#FEE2E2", alpha=0.85)
    ax1.scatter([5], [5], color="#0F172A", s=70, zorder=5)
    ax1.annotate(
        "Equilibrium\n(normal fare, ×1.0)",
        xy=(5, 5),
        xytext=(6.0, 6.7),
        arrowprops=dict(arrowstyle="->", color="#1E293B", lw=1.4),
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
    )
    ax1.text(
        1.0,
        7.1,
        "Excess demand\n(shortage → surge!)",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["danger"], alpha=0.9),
    )
    ax1.set_title("(a) When Demand Exceeds Driver Supply")
    ax1.set_xlabel("Quantity (rides)")
    ax1.set_ylabel("Price level")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10.2)
    ax1.legend(loc="upper right", fontsize=9)
    _despine(ax1)

    # (b) Surge multiplier vs Demand / Supply ratio
    ratio = np.linspace(0.2, 1.85, 300)
    surge = np.where(ratio <= 1.0, 1.0, 1.0 + 0.9 * (ratio - 1.0))
    ax2.plot(ratio, surge, color=PALETTE["svr"], lw=3.0, label="Surge multiplier rule")
    ax2.fill_between(ratio, 1.0, surge, where=(ratio > 1.0), color="#DBEAFE", alpha=0.85)
    ax2.axvline(1.0, color="#475569", linestyle=":", lw=1.8)
    ax2.scatter([1.0], [1.0], color=PALETTE["tree"], s=70, zorder=5)
    ax2.text(
        0.30,
        1.12,
        "Normal pricing\n(multiplier = 1.0×)",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["tree"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=PALETTE["tree"]),
    )
    ax2.text(
        1.18,
        1.48,
        "Surge zone\n(multiplier > 1.0×)",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["svr"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=PALETTE["svr"]),
    )
    ax2.set_title("(b) Surge Multiplier vs. Demand/Supply Ratio")
    ax2.set_xlabel("Demand / Supply Ratio")
    ax2.set_ylabel("Surge Multiplier (×)")
    ax2.set_xlim(0.2, 1.88)
    ax2.set_ylim(0.98, 1.78)
    _despine(ax2)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_02_system_architecture(path: Path | None = None) -> Path:
    """Figure 2: Complete end-to-end ML & Flask deployment architecture."""
    path = path or IMAGES_DIR / "fig02_system_architecture.png"
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "End-to-End System Architecture: From Raw Dataset to Live Web Application",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    def box(x, y, w, h, text, fc, ec, tc="#0F172A", lw=2.0, ls="-"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))

    # Row 1: Data -> Preprocessing -> Split
    box(0.4, 6.1, 3.8, 1.2, "pricing_dataset.csv\n71,534 rows · 257 zones", "#EFF6FF", PALETTE["svr"])
    box(5.1, 6.1, 3.8, 1.2, "Preprocessing & Features\nratio · rain · temp_c · logs · weekend", "#FEF3C7", PALETTE["linear"])
    box(9.8, 6.1, 3.8, 1.2, "Chronological Split (80/20)\n57,418 train · 14,081 test", "#ECFDF5", PALETTE["tree"])
    arrow(4.3, 6.7, 5.0, 6.7)
    arrow(9.0, 6.7, 9.7, 6.7)

    # Row 2: Three Models
    box(0.4, 4.1, 3.8, 1.25, "Linear Regression (OLS)\nR² = 0.8919 (clipped)\n0.03s · 1.1 KB", "#FFF7ED", PALETTE["linear"], ls="--")
    box(5.1, 4.1, 3.8, 1.25, "Decision Tree (CART) ★\nR² = 0.9739 (Winner)\n0.08s · 35 KB", "#D1FAE5", PALETTE["tree"], lw=2.6)
    box(9.8, 4.1, 3.8, 1.25, "SVR (RBF Kernel)\nR² = 0.9724 (Smooth)\n242s · 1.42 MB", "#DBEAFE", PALETTE["svr"], ls="--")
    arrow(7.0, 6.0, 2.3, 5.5)
    arrow(7.0, 6.0, 7.0, 5.5)
    arrow(7.0, 6.0, 11.7, 5.5)

    # Row 3: Evaluation
    box(2.6, 2.25, 8.8, 1.1, "Comprehensive Evaluation Suite\nR² · RMSE · MAE · MAPE · ±5% Acc · 4-Fold CV · Regime Errors · Tuning", "#F5F3FF", PALETTE["accent"])
    arrow(2.3, 4.0, 5.0, 3.45)
    arrow(7.0, 4.0, 7.0, 3.45)
    arrow(11.7, 4.0, 9.0, 3.45)

    # Row 4: Saved Models -> Flask App -> Browser GUI
    box(0.4, 0.35, 3.8, 1.15, "Saved Artifacts (models/)\n.pkl + .joblib bundles", "#F8FAFC", "#475569")
    box(5.1, 0.35, 3.8, 1.15, "Flask Web App (app/)\n/ · /predict · /code/<key>", "#FEF3C7", "#B45309", lw=2.2)
    box(9.8, 0.35, 3.8, 1.15, "Interactive Browser GUI\nSliders · Meter · Code Viewer", "#ECFDF5", PALETTE["tree"])
    arrow(4.2, 2.15, 2.3, 1.6)
    arrow(4.3, 0.92, 5.0, 0.92)
    arrow(9.0, 0.92, 9.7, 0.92)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_05_chronological_split(train: pd.DataFrame, test: pd.DataFrame, cut: pd.Timestamp, path: Path | None = None) -> Path:
    """Figure 5: Clean, overlap-free chronological 80/20 train-test split timeline."""
    path = path or IMAGES_DIR / "fig05_chronological_split.png"
    fig, ax = plt.subplots(figsize=(12, 4.0))
    ax.set_title(
        f"Cutoff: {cut.strftime('%Y-%m-%d %H:%M')}",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=16,
    )

    t_start = train["timestamp"].min()
    t_end = test["timestamp"].max()
    total_days = (t_end - t_start).total_seconds() / 86400.0
    train_days = (cut - t_start).total_seconds() / 86400.0
    test_days = (t_end - cut).total_seconds() / 86400.0

    ax.barh(0, train_days, left=0, height=0.45, color=PALETTE["svr"], edgecolor="white", label="Train Set (80%)")
    ax.barh(0, test_days, left=train_days, height=0.45, color=PALETTE["linear"], edgecolor="white", hatch="//", label="Test Set (20%)")

    ax.axvline(train_days, color=PALETTE["danger"], lw=2.4, linestyle="--")
    ax.annotate(
        f"Cutoff: {cut.strftime('%Y-%m-%d %H:%M')}",
        xy=(train_days, 0.25),
        xytext=(train_days - 3.6, 0.48),
        arrowprops=dict(arrowstyle="->", color=PALETTE["danger"], lw=1.6),
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["danger"], lw=1.2),
        zorder=6,
    )

    ax.text(
        train_days / 2,
        0,
        f"TRAIN (80%)\n{len(train):,} rows\nJan 01 – Jan 25, 19:00",
        ha="center",
        va="center",
        color="white",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        train_days + test_days / 2,
        0,
        f"TEST (20%)\n{len(test):,} rows\nJan 25, 20:00 – Feb 01",
        ha="center",
        va="center",
        color="#0F172A",
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["linear"], alpha=0.94),
    )

    tick_days = np.linspace(0, total_days, 8)
    tick_labels = [(t_start + pd.Timedelta(days=float(d))).strftime("%Y-%m-%d") for d in tick_days]
    ax.set_xticks(tick_days)
    ax.set_xticklabels(tick_labels, rotation=0, fontsize=9.5)
    ax.set_yticks([])
    ax.set_xlim(-0.3, total_days + 0.4)
    ax.set_ylim(-0.55, 0.65)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_15_flask_architecture(path: Path | None = None) -> Path:
    """Figure 15: Flask web application routes and data flow."""
    path = path or IMAGES_DIR / "fig15_flask_architecture.png"
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title(
        "Flask Web Application Architecture: Routes & Real-Time Inference Flow",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    def box(x, y, w, h, text, fc, ec, lw=2.0):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A")

    box(0.2, 1.8, 2.8, 2.4, "Browser UI\n(index.html + app.js)\n\n• Live input sliders\n• 3-model comparison\n• View Code modal\n• Dark / Light theme", "#F1E7DA", "#6F4E37", lw=2.4)
    box(5.0, 4.1, 3.6, 1.2, "GET /\nRender Surge Price Estimator", "#EFF6FF", PALETTE["svr"])
    box(5.0, 2.25, 3.6, 1.35, "POST /predict\nValidate inputs · Build 6 features\nQuery all 3 models + warning", "#ECFDF5", PALETTE["tree"], lw=2.4)
    box(5.0, 0.45, 3.6, 1.2, "GET /code/<key>\nReturn model Python source code", "#FEF3C7", PALETTE["linear"])
    box(9.9, 2.0, 2.9, 2.6, "Loaded Models (models/)\n\n• Decision Tree (.joblib)\n• SVR RBF Pipeline (.joblib)\n• Linear Reg. (.pkl)\n\nJSON response +\nextrapolation warning", "#F5F3FF", PALETTE["accent"], lw=2.2)

    ax.annotate("", xy=(4.9, 4.7), xytext=(3.1, 3.6), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax.text(3.7, 4.45, "1. Open app", ha="center", fontsize=9, fontweight="bold", color="#334155", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.annotate("", xy=(4.9, 2.95), xytext=(3.1, 3.0), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax.text(4.0, 3.22, "2. Sliders (JSON)", ha="center", fontsize=9, fontweight="bold", color="#334155", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.annotate("", xy=(4.9, 1.1), xytext=(3.1, 2.3), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax.text(3.95, 1.35, "3. Inspect code", ha="center", fontsize=9, fontweight="bold", color="#334155", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.annotate("", xy=(9.8, 3.3), xytext=(8.7, 3.05), arrowprops=dict(arrowstyle="<->", color=PALETTE["accent"], lw=2.2))
    ax.text(9.25, 3.55, "predict()", ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["accent"])

    fig.tight_layout()
    return _save_fig(fig, path)


# ===========================================================================
# 2. Exploratory Data Analysis Figures (Inspired by PDF Figs 3, 4 + Heatmap)
# ===========================================================================
def plot_03_eda_overview(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Figure 3: 3-panel EDA — target distribution, weather counts, surge by rain."""
    path = path or IMAGES_DIR / "fig03_eda_overview.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Exploratory Data Analysis — Target Distribution & Weather Impact (n = 71,499)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    # (a) Target distribution
    ax = axes[0]
    y = df[TARGET]
    ax.hist(y, bins=60, color=PALETTE["svr"], alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.axvline(y.mean(), color=PALETTE["danger"], linestyle="--", lw=2.2, label=f"Mean = {y.mean():.3f}")
    ax.axvline(y.median(), color=PALETTE["tree"], linestyle=":", lw=2.4, label=f"Median = {y.median():.3f}")
    pct_one = (y == 1.0).mean() * 100
    ax.text(
        1.34,
        ax.get_ylim()[1] * 0.65,
        f"{pct_one:.1f}% of rows\nare exactly 1.00×\n(no surge)",
        fontsize=9.5,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8"),
    )
    ax.set_title("(a) Target Surge Multiplier Distribution")
    ax.set_xlabel("surge_multiplier_noisy (×)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=9.5)
    _despine(ax)

    # (b) Weather bar chart
    ax = axes[1]
    counts = df["rain"].value_counts().sort_index()
    bars = ax.bar(
        ["Clear (rain = 0)", "Rain (rain = 1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[PALETTE["clear"], PALETTE["rain"]],
        width=0.52,
        edgecolor="#0F172A",
        linewidth=0.8,
    )
    for b in bars:
        h = b.get_height()
        pct = h / len(df) * 100
        ax.text(b.get_x() + b.get_width() / 2, h + 900, f"{h:,}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_title("(b) Weather Conditions (Balanced Split)")
    ax.set_ylabel("Hourly Zone Observations")
    ax.set_ylim(0, counts.max() * 1.18)
    _despine(ax)

    # (c) Surge by rain indicator
    ax = axes[2]
    data_groups = [df.loc[df["rain"] == 0, TARGET].values, df.loc[df["rain"] == 1, TARGET].values]
    bp = ax.boxplot(
        data_groups,
        tick_labels=["Clear (0)", "Rain (1)"],
        patch_artist=True,
        widths=0.45,
        showfliers=False,
        medianprops=dict(color="#0F172A", lw=2.2),
    )
    bp["boxes"][0].set_facecolor("#FEF3C7")
    bp["boxes"][0].set_edgecolor(PALETTE["linear"])
    bp["boxes"][1].set_facecolor("#DBEAFE")
    bp["boxes"][1].set_edgecolor(PALETTE["rain"])
    # Overlay jittered sample for clarity
    rng = np.random.default_rng(RANDOM_STATE)
    for idx, vals, col in [(1, data_groups[0], PALETTE["clear"]), (2, data_groups[1], PALETTE["rain"])]:
        samp = rng.choice(vals, size=min(1200, len(vals)), replace=False)
        ax.scatter(idx + rng.normal(0, 0.11, size=len(samp)), samp, s=5, alpha=0.18, color=col, edgecolors="none")
        ax.text(
            idx,
            1.76,
            f"mean = {vals.mean():.3f}",
            ha="center",
            fontweight="bold",
            fontsize=9.8,
            color=col,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.95),
        )
    ax.set_title("(c) Surge Multiplier by Rain Indicator")
    ax.set_ylabel("Surge Multiplier (×)")
    ax.set_ylim(0.97, 1.84)
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_04_demand_supply_vs_surge(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Figure 4: Central relationship — demand/supply ratio vs surge, colored by rain."""
    path = path or IMAGES_DIR / "fig04_demand_supply_vs_surge.png"
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_title(
        "Surge Multiplier vs. Demand/Supply Ratio — Kink Near 1.0 and Rain Upward Shift",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    sample = df.sample(min(10_000, len(df)), random_state=RANDOM_STATE)
    clear_df = sample[sample["rain"] == 0]
    rain_df = sample[sample["rain"] == 1]

    ax.scatter(clear_df["demand_supply_ratio"], clear_df[TARGET], s=9, alpha=0.28, color=PALETTE["clear"], label="Clear (rain = 0)", edgecolors="none")
    ax.scatter(rain_df["demand_supply_ratio"], rain_df[TARGET], s=11, alpha=0.32, color=PALETTE["rain"], marker="x", label="Rain (rain = 1)")

    ax.axvline(1.0, color=PALETTE["tree"], linestyle="--", lw=1.8, label="Supply = Demand (ratio = 1.0)")
    ax.axvline(TRAINING_BOUNDS["ratio_max"], color=PALETTE["danger"], linestyle=":", lw=2.2, label=f"Training limit (ratio = {TRAINING_BOUNDS['ratio_max']})")

    ax.text(
        1.62,
        1.15,
        "Extrapolation warning\nthreshold (ratio = 1.86)",
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["danger"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=PALETTE["danger"]),
    )
    ax.annotate(
        "Rain shifts surge\nupward by ~+0.10 to +0.20×",
        xy=(1.32, 1.38),
        xytext=(1.12, 1.63),
        arrowprops=dict(arrowstyle="->", color=PALETTE["rain"], lw=1.8),
        fontsize=10,
        fontweight="bold",
        color=PALETTE["rain"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=PALETTE["rain"]),
    )
    ax.annotate(
        "Flat floor at 1.0× when\nclear & ratio ≤ 1.0",
        xy=(0.62, 1.02),
        xytext=(0.26, 1.25),
        arrowprops=dict(arrowstyle="->", color=PALETTE["linear"], lw=1.8),
        fontsize=10,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=PALETTE["linear"]),
    )

    ax.set_xlabel("Demand / Supply Ratio (demand / supply)")
    ax.set_ylabel("Surge Multiplier (×)")
    ax.set_xlim(0.15, 1.96)
    ax.set_ylim(0.96, 1.78)
    ax.legend(loc="upper left", fontsize=10)
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_05b_correlation_heatmap(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Feature correlation heatmap across numeric raw & engineered columns."""
    path = path or IMAGES_DIR / "fig05b_correlation_heatmap.png"
    cols = [
        "demand",
        "supply",
        "demand_supply_ratio",
        "log_demand",
        "log_supply",
        "rain",
        "temp_c",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        TARGET,
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Pearson r"},
        annot_kws={"size": 9},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap — Demand/Supply Ratio & Rain Dominate", fontsize=13, pad=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    return _save_fig(fig, path)


# ===========================================================================
# 3. Per-Algorithm Theory & Tuning Figures (PDF Figs 6, 7, 8, 9, + Tree Tuning)
# ===========================================================================
def plot_06_linear_regression_theory_and_weights(
    lr_model,
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    path: Path | None = None,
) -> Path:
    """Figure 6: Linear Regression OLS intuition + learned coefficient bar chart."""
    path = path or IMAGES_DIR / "fig06_linear_regression_theory_and_weights.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle("Model 1: Linear Regression — Geometric Intuition & Learned Weights", fontsize=14, fontweight="bold", y=1.02, color="#0F172A")

    # (a) True non-linear surge vs Linear Regression fit (rain=0 slice)
    clear = df[(df["rain"] == 0)].sample(min(1500, len(df[df["rain"] == 0])), random_state=RANDOM_STATE)
    ax1.scatter(clear["demand_supply_ratio"], clear[TARGET], s=10, alpha=0.25, color=PALETTE["clear"], label="Actual data (Clear)")
    grid_ratio = np.linspace(0.2, 1.82, 120)
    # Build synthetic grid holding supply=20, temp=13, rain=0, weekend=0
    grid_df = pd.DataFrame(
        {
            "demand_supply_ratio": grid_ratio,
            "rain": 0,
            "temp_c": 13.0,
            "log_demand": np.log1p(grid_ratio * 20.0),
            "log_supply": np.full_like(grid_ratio, np.log1p(20.0)),
            "is_weekend": 0,
        }
    )[features]
    y_lr_raw = lr_model.predict(grid_df)
    y_lr_clip = np.clip(y_lr_raw, 1.0, None)
    ax1.plot(grid_ratio, y_lr_raw, color=PALETTE["danger"], ls="--", lw=2.2, label="Unclipped OLS line")
    ax1.plot(grid_ratio, y_lr_clip, color=PALETTE["linear"], lw=2.8, label="Clipped OLS (≥ 1.0)")
    ax1.axhline(1.0, color="#64748B", ls=":", lw=1.4)
    ax1.fill_between(grid_ratio, y_lr_raw, 1.0, where=(y_lr_raw < 1.0), color="#FEE2E2", alpha=0.7)
    ax1.text(0.35, 0.84, "Predicts < 1.0\n(25.1% of test rows!)", fontsize=9, fontweight="bold", color=PALETTE["danger"])
    ax1.set_title("(a) OLS Straight Line vs. Piecewise Surge Curve")
    ax1.set_xlabel("Demand / Supply Ratio (Clear weather)")
    ax1.set_ylabel("Surge Multiplier (×)")
    ax1.set_ylim(0.78, 1.62)
    ax1.legend(loc="upper left", fontsize=9)
    _despine(ax1)

    # (b) Learned coefficients horizontal bar chart
    coefs = pd.Series(lr_model.coef_, index=features).sort_values()
    colors = [PALETTE["tree"] if v >= 0 else PALETTE["danger"] for v in coefs.values]
    bars = ax2.barh(coefs.index, coefs.values, color=colors, edgecolor="#0F172A", linewidth=0.7, height=0.58)
    ax2.axvline(0, color="#0F172A", lw=1.2)
    for b, v in zip(bars, coefs.values):
        offset = 0.03 if v >= 0 else -0.03
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.4f}", va="center", ha=ha, fontweight="bold", fontsize=9.5)
    ax2.set_title(f"(b) Learned OLS Coefficients (Intercept b₀ = {lr_model.intercept_:+.4f})")
    ax2.set_xlabel("Coefficient Weight")
    ax2.set_xlim(-0.85, 1.25)
    _despine(ax2)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_07_decision_tree_theory_and_splits(dt_model, path: Path | None = None) -> Path:
    """Figure 7: Decision Tree 2D feature partitioning + actual top-3-level tree."""
    path = path or IMAGES_DIR / "fig07_decision_tree_theory_and_splits.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.suptitle("Model 2: Decision Tree Regression — Axis-Aligned Partitioning & Learned Splits", fontsize=14, fontweight="bold", y=1.02, color="#0F172A")

    # (a) 2D Partitioning intuition (Ratio x Rain)
    x_bounds = [0.15, 0.45, 0.78, 1.00, 1.16, 1.42, 1.65, 1.88]
    clear_vals = [1.01, 1.01, 1.02, 1.14, 1.28, 1.39, 1.48]
    rain_vals = [1.02, 1.06, 1.15, 1.25, 1.38, 1.52, 1.62]
    cmap = plt.cm.YlGnBu
    norm = plt.Normalize(1.0, 1.65)
    for i in range(len(x_bounds) - 1):
        for y0, y1, val in [(0.0, 0.5, clear_vals[i]), (0.5, 1.0, rain_vals[i])]:
            rect = mpatches.Rectangle((x_bounds[i], y0), x_bounds[i + 1] - x_bounds[i], y1 - y0, facecolor=cmap(norm(val)), edgecolor="white", lw=1.8)
            ax1.add_patch(rect)
            cx = (x_bounds[i] + x_bounds[i + 1]) / 2
            ax1.text(cx, (y0 + y1) / 2, f"{val:.2f}×", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A" if val < 1.35 else "white")
    ax1.axhline(0.5, color="#0F172A", lw=2.5, ls="--")
    ax1.set_title("(a) Recursive Axis-Aligned Regions (Constant Leaf Predictions)")
    ax1.set_xlabel("Demand / Supply Ratio")
    ax1.set_ylabel("Weather Band")
    ax1.set_yticks([0.25, 0.75])
    ax1.set_yticklabels(["Clear\n(rain = 0)", "Rain\n(rain = 1)"], fontweight="bold", fontsize=9.5)
    ax1.set_xlim(0.15, 1.88)
    ax1.set_ylim(0.0, 1.0)

    # (b) Actual top-3 levels of the trained Decision Tree
    ax2.set_xlim(0, 10)
    ax2.set_ylim(-0.75, 10.3)
    ax2.axis("off")
    ax2.set_title(f"(b) Top 3 Levels of Trained Tree (depth={dt_model.get_depth()}, {dt_model.tree_.node_count} nodes, {dt_model.get_n_leaves()} leaves)")

    tree = dt_model.tree_
    feat_names = list(dt_model.feature_names_in_)

    def draw_node(node_id, x, y, dx, level):
        if node_id == -1:
            box = mpatches.FancyBboxPatch((x - 0.56, y - 0.42), 1.12, 0.84, boxstyle="round,pad=0.05", fc="#E2E8F0", ec="#64748B", lw=1.1)
            ax2.add_patch(box)
            ax2.text(x, y, "deeper\nsplits", ha="center", va="center", fontsize=7.6, color="#334155", fontweight="bold")
            return
        f_name = feat_names[tree.feature[node_id]]
        thresh = tree.threshold[node_id]
        samples = int(tree.n_node_samples[node_id])
        val = float(tree.value[node_id][0][0])
        if level == 0:
            fc, ec, tc = "#D1FAE5", PALETTE["tree"], "#064E3B"
        elif level == 1:
            fc, ec, tc = "#ECFDF5", "#10B981", "#0F172A"
        else:
            fc, ec, tc = "#F0FDF4", "#34D399", "#0F172A"
        w = 2.45 if level == 0 else (2.20 if level == 1 else 1.98)
        h = 1.28 if level < 2 else 1.20
        box = mpatches.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec=ec, lw=1.6)
        ax2.add_patch(box)
        short_f = "ratio" if f_name == "demand_supply_ratio" else f_name
        txt = f"{short_f} ≤ {thresh:.3f}\nn = {samples:,}\nŷ = {val:.3f}×"
        ax2.text(x, y, txt, ha="center", va="center", fontsize=8.2 if level < 2 else 7.3, fontweight="bold", color=tc)

        left = tree.children_left[node_id]
        right = tree.children_right[node_id]
        y_next = y - 2.45
        dx_next = dx / 2.15
        if level < 2:
            for child, cx, lbl in [(left, x - dx, "True"), (right, x + dx, "False")]:
                ax2.annotate("", xy=(cx, y_next + 0.72), xytext=(x, y - h / 2 - 0.04), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.4))
                ax2.text((x + cx) / 2 + (-0.20 if cx < x else 0.20), (y + y_next) / 2, lbl, fontsize=8.2, fontweight="bold", color="#475569", ha="center")
                draw_node(child, cx, y_next, dx_next, level + 1)
        else:
            for cx in (x - 0.54, x + 0.54):
                ax2.annotate("", xy=(cx, y_next + 0.48), xytext=(x, y - h / 2 - 0.04), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.1))
                draw_node(-1, cx, y_next, dx_next, level + 1)

    draw_node(0, 5.0, 8.8, 2.35, 0)
    ax2.text(
        5.0,
        -0.35,
        "Impurity importance: demand_supply_ratio = 79.4%   |   rain = 20.5%",
        ha="center",
        fontsize=9.3,
        fontweight="bold",
        color=PALETTE["tree"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=PALETTE["tree"], lw=1.1),
    )

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_08_svr_epsilon_tube(path: Path | None = None) -> Path:
    """Figure 8: Support Vector Regression epsilon-tube illustration."""
    path = path or IMAGES_DIR / "fig08_svr_epsilon_tube.png"
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_title(
        "Model 3: Support Vector Regression (SVR) — The ε-Insensitive Tube & Support Vectors",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    rng = np.random.default_rng(7)
    x = np.linspace(0, 10, 300)
    f_x = 1.1 + 0.045 * (x - 2.2) ** 2
    eps = 0.22

    ax.fill_between(x, f_x - eps, f_x + eps, color="#BFDBFE", alpha=0.65, label="ε-insensitive tube (half-width ε)")
    ax.plot(x, f_x, color=PALETTE["svr"], lw=2.8, label="Learned smooth RBF function f(x)")
    ax.plot(x, f_x + eps, color=PALETTE["svr"], lw=1.2, ls="--", alpha=0.8)
    ax.plot(x, f_x - eps, color=PALETTE["svr"], lw=1.2, ls="--", alpha=0.8)

    x_pts = np.linspace(0.3, 9.6, 42)
    y_clean = 1.1 + 0.045 * (x_pts - 2.2) ** 2
    noise = rng.normal(0, 0.16, size=len(x_pts))
    noise[::4] = np.where(y_clean[::4] > 2.5, 0.28, -0.26)
    y_pts = y_clean + noise
    dist = np.abs(y_pts - y_clean)
    inside = dist < eps
    on_or_out = ~inside

    ax.scatter(x_pts[inside], y_pts[inside], s=55, facecolor="white", edgecolor="#334155", lw=1.4, zorder=4, label="Inside tube (zero loss, ignored)")
    ax.scatter(x_pts[on_or_out], y_pts[on_or_out], s=62, facecolor=PALETTE["danger"], edgecolor="#7F1D1D", lw=1.1, zorder=5, label="Support vectors (define f(x))")

    # Annotate tube width 2ε cleanly in open space
    x_arr = 7.6
    y_arr = 1.1 + 0.045 * (x_arr - 2.2) ** 2
    ax.annotate("", xy=(x_arr, y_arr + eps), xytext=(x_arr, y_arr - eps), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=2.0))
    ax.annotate(
        "Tube width = 2ε\n(ε = 0.02 in our model)",
        xy=(x_arr - 0.05, y_arr),
        xytext=(3.3, 2.95),
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6, connectionstyle="arc3,rad=-0.12"),
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#0F172A", alpha=0.95),
        zorder=6,
    )

    ax.set_xlabel("Standardized Feature Space (x)")
    ax.set_ylabel("Target Surge Multiplier (y)")
    ax.legend(loc="upper left", fontsize=9.5)
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_09_svr_tuning_heatmap(tuning_df: pd.DataFrame, path: Path | None = None) -> Path:
    """Figure 9: Color heatmap of SVR validation R² across C × epsilon."""
    path = path or IMAGES_DIR / "fig09_svr_tuning_heatmap.png"
    pivot = tuning_df.pivot(index="C", columns="epsilon", values="R2")
    pivot = pivot.sort_index(ascending=True)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        cbar_kws={"label": "Validation R² (higher is better)"},
        ax=ax,
    )
    ax.set_title(
        "SVR Hyperparameter Tuning: Validation R² across (C, ε)\n(8,000-row sample fit · last 20% of training hours as validation)",
        fontsize=12.5,
        pad=12,
    )
    ax.set_xlabel("Epsilon (ε — tube width)")
    ax.set_ylabel("C (regularization parameter)")
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_09b_decision_tree_tuning(tree_tuning_df: pd.DataFrame, path: Path | None = None) -> Path:
    """Decision Tree depth & leaf regularization trade-off (overfitting proof)."""
    path = path or IMAGES_DIR / "fig09b_decision_tree_tuning.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))
    fig.suptitle("Decision Tree Regularization: Controlling Overfitting via max_depth & min_samples_leaf", fontsize=13.5, fontweight="bold", y=1.02, color="#0F172A")

    depth_order = ["3", "5", "6", "8", "10", "12", "None"]

    def _norm_depth(val) -> str:
        if pd.isna(val) or str(val).strip().lower() in ("none", "nan"):
            return "None"
        try:
            return str(int(float(val)))
        except ValueError:
            return str(val).strip()

    def sort_by_depth(frame: pd.DataFrame) -> pd.DataFrame:
        f = frame.copy()
        f["d_str"] = f["max_depth"].map(_norm_depth)
        f = f[f["d_str"].isin(depth_order)].copy()
        f["order"] = f["d_str"].map({k: i for i, k in enumerate(depth_order)})
        return f.sort_values("order").reset_index(drop=True)

    # (a) Train vs Val R² by max_depth (at min_samples_leaf = 20)
    sub = sort_by_depth(tree_tuning_df[tree_tuning_df["min_samples_leaf"] == 20])
    x_labels = sub["d_str"].tolist()
    x_pos = np.arange(len(x_labels))
    ax1.plot(x_pos, sub["train_R2"], marker="o", lw=2.5, color=PALETTE["linear"], label="Train R²")
    ax1.plot(x_pos, sub["val_R2"], marker="s", lw=2.5, color=PALETTE["tree"], label="Validation R²")
    best_idx = x_labels.index("8")
    ax1.scatter([best_idx], [sub.iloc[best_idx]["val_R2"]], s=150, color=PALETTE["danger"], zorder=6, label="Selected (depth=8)")
    ax1.annotate(
        "Unconstrained tree:\nhighest train, lower val!",
        xy=(len(x_labels) - 1, sub.iloc[-1]["val_R2"]),
        xytext=(3.6, 0.938),
        arrowprops=dict(arrowstyle="->", color=PALETTE["danger"], lw=1.6),
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec=PALETTE["danger"]),
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0.915, 0.992)
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("R² Score")
    ax1.set_title("(a) Train vs. Validation R² by Tree Depth (min_samples_leaf = 20)")
    ax1.legend(loc="lower left", fontsize=8.8)
    _despine(ax1)

    # (b) Overfit gap vs depth for different min_samples_leaf
    for msl, col in [(5, PALETTE["danger"]), (20, PALETTE["tree"]), (50, PALETTE["svr"])]:
        s = sort_by_depth(tree_tuning_df[tree_tuning_df["min_samples_leaf"] == msl])
        ax2.plot(x_pos, s["overfit_gap"], marker="o", lw=2.2, color=col, label=f"min_samples_leaf = {msl}")
    best_gap = float(sub.iloc[best_idx]["overfit_gap"])
    ax2.axvline(best_idx, color="#475569", ls="--", lw=1.5)
    ax2.text(
        best_idx + 0.18,
        0.0155,
        f"Selected model:\ndepth=8, leaf=20\n(gap = {best_gap:.4f})",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["tree"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=PALETTE["tree"]),
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(0.0, 0.021)
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("Overfitting Gap (Train R² − Val R²)")
    ax2.set_title("(b) Overfitting Gap Across Depth & Leaf Constraints")
    ax2.legend(loc="upper left", fontsize=8.8)
    _despine(ax2)

    fig.tight_layout()
    return _save_fig(fig, path)


# ===========================================================================
# 4. Individual Model Explanation Bar Charts
# ===========================================================================
def plot_bar_linear_regression(
    scores: dict,
    lr_model,
    y_test: pd.Series,
    y_pred_lr: np.ndarray,
    test_df: pd.DataFrame,
    features: list[str] = FEATURES,
    path: Path | None = None,
) -> Path:
    """Dedicated 3-panel bar chart explaining Linear Regression performance & limitations."""
    path = path or IMAGES_DIR / "fig_bar_linear_regression.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    fig.suptitle("Linear Regression — Explained & Evaluated (OLS)", fontsize=14.5, fontweight="bold", y=1.02, color="#B45309")

    # (a) Train vs Test R² and Acc@5%
    ax = axes[0]
    labels = ["Train R²\n(raw)", "Test R²\n(raw)", "Train R²\n(clipped)", "Test R²\n(clipped)"]
    vals = [
        scores["Linear Regression (raw) | train"]["R2"],
        scores["Linear Regression (raw) | test"]["R2"],
        scores["Linear Regression (clipped) | train"]["R2"],
        scores["Linear Regression (clipped) | test"]["R2"],
    ]
    bars = ax.bar(labels, vals, color=["#FCD34D", "#F59E0B", "#D97706", "#B45309"], edgecolor="#0F172A", lw=0.8, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("R² Score")
    ax.set_title("(a) R²: Raw vs. Clipped at 1.0×")
    _despine(ax)

    # (b) Coefficient magnitudes bar chart
    ax = axes[1]
    coefs = pd.Series(lr_model.coef_, index=features).sort_values()
    colors = [PALETTE["svr"] if v >= 0 else PALETTE["danger"] for v in coefs.values]
    bars = ax.barh(coefs.index, np.abs(coefs.values), color=colors, edgecolor="#0F172A", lw=0.7, height=0.58)
    for b, v in zip(bars, coefs.values):
        ax.text(abs(v) + 0.025, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", fontweight="bold", fontsize=9)
    ax.set_xlim(0, 1.22)
    ax.set_xlabel("|Coefficient| (red = negative effect)")
    ax.set_title("(b) Learned Feature Weights (|w|)")
    _despine(ax)

    # (c) RMSE across Demand/Supply ratio regimes
    ax = axes[2]
    bins = [0.0, 0.85, 1.05, 1.40, 2.5]
    rlabels = ["Surplus\n(≤0.85)", "Kink\n(0.85–1.05)", "Moderate\n(1.05–1.40)", "High Surge\n(>1.40)"]
    rb = pd.cut(test_df["demand_supply_ratio"], bins=bins, labels=rlabels)
    rmses = [
        np.sqrt(mean_squared_error(y_test[rb == lbl], y_pred_lr[rb == lbl])) for lbl in rlabels
    ]
    bars = ax.bar(rlabels, rmses, color=["#FBBF24", "#F59E0B", "#EA580C", PALETTE["danger"]], edgecolor="#0F172A", lw=0.8, width=0.58)
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.2)
    ax.set_ylim(0, max(rmses) * 1.22)
    ax.set_ylabel("Test RMSE (lower is better)")
    ax.set_title("(c) Where Linear Regression Struggles")
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_bar_decision_tree(
    scores: dict,
    dt_model,
    tree_tuning_df: pd.DataFrame,
    features: list[str] = FEATURES,
    path: Path | None = None,
) -> Path:
    """Dedicated 3-panel bar chart explaining Decision Tree performance, importances, and regularization."""
    path = path or IMAGES_DIR / "fig_bar_decision_tree.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    fig.suptitle("Decision Tree Regression — Explained & Evaluated (★ Best Overall)", fontsize=14.5, fontweight="bold", y=1.02, color="#047857")

    # (a) Key test metrics (% scale: R² and Acc@5%)
    ax = axes[0]
    cats = ["Train R²", "Test R²", "Acc ±5%", "Surge Det.\n(>1.05)"]
    vals = [
        scores["Decision Tree | train"]["R2"] * 100,
        scores["Decision Tree | test"]["R2"] * 100,
        scores["Decision Tree | test"]["Acc5_pct"],
        scores["Decision Tree | test"]["SurgeDet_pct"],
    ]
    bars = ax.bar(cats, vals, color=["#34D399", "#059669", "#10B981", "#047857"], edgecolor="#0F172A", lw=0.8, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(88, 101.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) High Accuracy & Zero Overfitting")
    _despine(ax)

    # (b) Feature importances
    ax = axes[1]
    imp = pd.Series(dt_model.feature_importances_, index=features).sort_values(ascending=True)
    bars = ax.barh(imp.index, imp.values * 100, color=PALETTE["tree"], edgecolor="#0F172A", lw=0.7, height=0.58)
    for b, v in zip(bars, imp.values * 100):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontweight="bold", fontsize=9.2)
    ax.set_xlim(0, 96)
    ax.set_xlabel("Impurity-Based Importance (%)")
    ax.set_title("(b) What the Tree Splits On")
    _despine(ax)

    # (c) Underfit vs Optimal vs Overfit Val R² & Overfit Gap
    ax = axes[2]
    sub = tree_tuning_df[tree_tuning_df["min_samples_leaf"] == 20].copy()
    def _nd(v):
        if pd.isna(v) or str(v).strip().lower() in ("none", "nan"):
            return "None"
        try:
            return str(int(float(v)))
        except ValueError:
            return str(v).strip()
    sub["d_str"] = sub["max_depth"].map(_nd)
    pick_depths = ["3", "8", "None"]
    sel = sub[sub["d_str"].isin(pick_depths)].copy()
    sel["order"] = sel["d_str"].map({"3": 0, "8": 1, "None": 2})
    sel = sel.sort_values("order")
    clabels = ["Underfit\n(depth=3)", "Optimal ★\n(depth=8, leaf=20)", "Overfit\n(unconstrained)"]
    x = np.arange(3)
    w = 0.35
    ax.bar(x - w / 2, sel["train_R2"], width=w, color=PALETTE["linear"], edgecolor="#0F172A", lw=0.7, label="Train R²")
    ax.bar(x + w / 2, sel["val_R2"], width=w, color=PALETTE["tree"], edgecolor="#0F172A", lw=0.7, label="Val R²")
    for i, (trv, vlv) in enumerate(zip(sel["train_R2"], sel["val_R2"])):
        ax.text(i - w / 2, trv + 0.002, f"{trv:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, vlv + 0.002, f"{vlv:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=9)
    ax.set_ylim(0.91, 0.992)
    ax.set_ylabel("R² Score")
    ax.set_title("(c) Why Regularization Matters")
    ax.legend(loc="lower right", fontsize=8.8)
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_bar_svr(
    scores: dict,
    svr_tuning_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
    path: Path | None = None,
) -> Path:
    """Dedicated 3-panel bar chart explaining SVR accuracy, hyperparameter sensitivity, and compute cost."""
    path = path or IMAGES_DIR / "fig_bar_svr.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    fig.suptitle("Support Vector Regression (RBF) — Explained & Evaluated", fontsize=14.5, fontweight="bold", y=1.02, color="#1D4ED8")

    # (a) SVR accuracy metrics
    ax = axes[0]
    cats = ["Train R²", "Test R²", "Acc ±5%", "Surge Det.\n(>1.05)"]
    vals = [
        scores["SVR | train"]["R2"] * 100,
        scores["SVR | test"]["R2"] * 100,
        scores["SVR | test"]["Acc5_pct"],
        scores["SVR | test"]["SurgeDet_pct"],
    ]
    bars = ax.bar(cats, vals, color=["#60A5FA", "#2563EB", "#3B82F6", "#1D4ED8"], edgecolor="#0F172A", lw=0.8, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(88, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) Smooth Non-Linear Accuracy")
    _despine(ax)

    # (b) Effect of epsilon (tube width) on Validation R² (averaged across C, plus best C=1)
    ax = axes[1]
    sub_c1 = svr_tuning_df[svr_tuning_df["C"] == 1.0].sort_values("epsilon")
    labels = [f"ε = {e:.2f}" + ("\n(selected)" if abs(e - 0.02) < 1e-6 else "") for e in sub_c1["epsilon"]]
    vals = sub_c1["R2"].values
    colors = [PALETTE["svr"] if abs(e - 0.02) < 1e-6 else ("#93C5FD" if e < 0.03 else PALETTE["danger"]) for e in sub_c1["epsilon"]]
    bars = ax.bar(labels, vals, color=colors, edgecolor="#0F172A", lw=0.8, width=0.52)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0.92, 0.99)
    ax.set_ylabel("Validation R² (C = 1.0)")
    ax.set_title("(b) Sensitivity to Tube Width ε")
    _despine(ax)

    # (c) Training time comparison (log scale) showing SVR's main weakness
    ax = axes[2]
    eff = efficiency_df[efficiency_df["Model"].isin(["Linear Regression", "Decision Tree", "SVR (RBF)"])]
    t_vals = eff["Train Time (s)"].values
    m_names = eff["Model"].values
    cols = [PALETTE["linear"], PALETTE["tree"], PALETTE["svr"]]
    bars = ax.bar(m_names, t_vals, color=cols, edgecolor="#0F172A", lw=0.8, width=0.52)
    ax.set_yscale("log")
    for b, v in zip(bars, t_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.3f}s" if v < 1 else f"{v:.1f}s", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0.01, max(t_vals) * 4)
    ax.set_ylabel("Training Time in Seconds (log scale)")
    ax.set_title("(c) Main Trade-off: High Compute Cost")
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


# ===========================================================================
# 5. Head-to-Head Model Comparison & Deep Evaluation Figures (PDF Figs 10–14 + 16–17)
# ===========================================================================
def plot_10_model_comparison_bars(scores: dict, path: Path | None = None) -> Path:
    """Figure 10: 4-panel color bar chart comparing all models on R², RMSE, MAE, and Acc@5%."""
    path = path or IMAGES_DIR / "fig10_model_comparison_bars.png"
    order = [
        ("Mean baseline | test", "Mean\nBaseline", PALETTE["baseline"]),
        ("Linear Regression (clipped) | test", "Linear\nRegression", PALETTE["linear"]),
        ("Decision Tree | test", "Decision\nTree ★", PALETTE["tree"]),
        ("SVR | test", "SVR\n(RBF)", PALETTE["svr"]),
    ]
    keys = [k for k, _, _ in order]
    names = [n for _, n, _ in order]
    colors = [c for _, _, c in order]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.8))
    fig.suptitle("Head-to-Head Model Comparison on Chronological Test Set (14,081 rows)", fontsize=14.5, fontweight="bold", y=1.02, color="#0F172A")

    panels = [
        ("R2", "R² Score (higher is better)", (0, 1.12), "{:.4f}"),
        ("RMSE", "RMSE (lower is better)", (0, 0.172), "{:.4f}"),
        ("MAE", "MAE (lower is better)", (0, 0.138), "{:.4f}"),
        ("Acc5_pct", "Accuracy within ±5% (%)", (0, 112), "{:.2f}%"),
    ]
    for ax, (metric, title, ylim, fmt) in zip(axes, panels):
        vals = [scores[k][metric] for k in keys]
        bars = ax.bar(names, vals, color=colors, edgecolor="#0F172A", lw=0.8, width=0.58)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + ylim[1] * 0.025,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9,
            )
        ax.set_title(title, fontsize=11.5)
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", labelsize=9)
        _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_11_predicted_vs_actual(
    y_test: pd.Series,
    preds: dict[str, np.ndarray],
    scores: dict,
    path: Path | None = None,
) -> Path:
    """Figure 11: 3-panel Predicted vs Actual scatter across Linear, Decision Tree, and SVR."""
    path = path or IMAGES_DIR / "fig11_predicted_vs_actual.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), sharey=True)
    fig.suptitle(
        "Predicted vs. Actual Surge Multiplier on Test Set (dots on dashed line = perfect prediction)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    specs = [
        ("Linear Regression (clipped)", "Linear Regression (clipped)", "Linear Regression\nR² = {:.4f} (raw {:.4f})", PALETTE["linear"]),
        ("Decision Tree", "Decision Tree", "Decision Tree ★\nR² = {:.4f}", PALETTE["tree"]),
        ("SVR (RBF)", "SVR", "SVR (RBF)\nR² = {:.4f}", PALETTE["svr"]),
    ]
    y_arr = np.asarray(y_test)
    step = max(1, len(y_arr) // 3500)

    for ax, (pred_key, score_key, title_fmt, col) in zip(axes, specs):
        yp = preds[pred_key]
        r2_t = scores[f"{score_key} | test"]["R2"]
        if "raw" in title_fmt:
            raw_r2 = scores["Linear Regression (raw) | test"]["R2"]
            title = title_fmt.format(r2_t, raw_r2)
        else:
            title = title_fmt.format(r2_t)
        ax.scatter(y_arr[::step], yp[::step], s=7, alpha=0.28, color=col, edgecolors="none")
        ax.plot([1.0, 1.78], [1.0, 1.78], color=PALETTE["danger"], ls="--", lw=2.0, label="Perfect prediction")
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Actual Surge Multiplier (×)")
        ax.set_xlim(0.98, 1.80)
        ax.set_ylim(0.98, 1.80)
        ax.legend(loc="upper left", fontsize=8.8)
        _despine(ax)

    axes[0].set_ylabel("Predicted Surge Multiplier (×)")
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_12_residual_distributions(
    y_test: pd.Series,
    preds: dict[str, np.ndarray],
    path: Path | None = None,
) -> Path:
    """Figure 12: 3-panel residual distributions (Actual - Predicted) on test set."""
    path = path or IMAGES_DIR / "fig12_residual_distributions.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Test-Set Residual Distributions (Actual − Predicted): Tight & Centered at 0 = Unbiased",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    specs = [
        ("Linear Regression (clipped)", "Linear Regression", PALETTE["linear"]),
        ("Decision Tree", "Decision Tree ★", PALETTE["tree"]),
        ("SVR (RBF)", "SVR (RBF)", PALETTE["svr"]),
    ]
    y_arr = np.asarray(y_test)
    for ax, (key, label, col) in zip(axes, specs):
        res = y_arr - preds[key]
        rmse = float(np.sqrt(np.mean(res ** 2)))
        ax.hist(res, bins=55, color=col, alpha=0.82, edgecolor="white", lw=0.4)
        ax.axvline(0, color="#0F172A", ls="--", lw=2.0)
        ax.axvline(-rmse, color=PALETTE["danger"], ls=":", lw=1.4, label=f"±RMSE ({rmse:.4f})")
        ax.axvline(rmse, color=PALETTE["danger"], ls=":", lw=1.4)
        ax.set_title(f"{label}\nmean = {res.mean():+.4f} · RMSE = {rmse:.4f}", fontsize=11)
        ax.set_xlabel("Residual (Actual − Predicted)")
        ax.set_xlim(-0.18, 0.18)
        ax.legend(fontsize=8.8)
        _despine(ax)

    axes[0].set_ylabel("Test Observations")
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_13_feature_importance_comparison(
    dt_model,
    lr_model,
    svr_perm_imp: dict[str, float],
    features: list[str] = FEATURES,
    path: Path | None = None,
) -> Path:
    """Figure 13: 3-panel feature importance across Decision Tree, Linear Regression, and SVR."""
    path = path or IMAGES_DIR / "fig13_feature_importance_comparison.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(
        "Feature Importance Across All Three Models — Unanimous Agreement on Key Drivers",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    # (a) Decision Tree impurity importance
    ax = axes[0]
    dt_imp = pd.Series(dt_model.feature_importances_, index=features).sort_values(ascending=True)
    bars = ax.barh(dt_imp.index, dt_imp.values * 100, color=PALETTE["tree"], edgecolor="#0F172A", lw=0.7)
    for b, v in zip(bars, dt_imp.values * 100):
        ax.text(v + 1.3, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontweight="bold", fontsize=8.8)
    ax.set_xlim(0, 96)
    ax.set_xlabel("Importance (%)")
    ax.set_title("(a) Decision Tree (Impurity)")
    _despine(ax)

    # (b) Linear Regression |coefficients|
    ax = axes[1]
    lr_imp = pd.Series(np.abs(lr_model.coef_), index=features).sort_values(ascending=True)
    bars = ax.barh(lr_imp.index, lr_imp.values, color=PALETTE["linear"], edgecolor="#0F172A", lw=0.7)
    for b, v in zip(bars, lr_imp.values):
        ax.text(v + 0.025, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontweight="bold", fontsize=8.8)
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("|OLS Coefficient|")
    ax.set_title("(b) Linear Regression (|Weight|)")
    _despine(ax)

    # (c) SVR permutation importance (R² drop)
    ax = axes[2]
    svr_imp = pd.Series(svr_perm_imp).sort_values(ascending=True)
    bars = ax.barh(svr_imp.index, svr_imp.values, color=PALETTE["svr"], edgecolor="#0F172A", lw=0.7)
    vmax = max(float(svr_imp.max()), 0.01)
    for b, v in zip(bars, svr_imp.values):
        ax.text(max(v, 0) + vmax * 0.025, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontweight="bold", fontsize=8.8)
    ax.set_xlim(0, vmax * 1.25)
    ax.set_xlabel("Mean R² Drop when Shuffled")
    ax.set_title("(c) SVR (Test Permutation Importance)")
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_14_temporal_stability_and_surge_detection(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    preds: dict[str, np.ndarray],
    path: Path | None = None,
) -> Path:
    """Figure 14: Daily RMSE stability across test week + surge-event detection bar chart."""
    path = path or IMAGES_DIR / "fig14_temporal_stability_and_surge_detection.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9))
    fig.suptitle("Temporal Generalization & Practical Surge Detection Performance", fontsize=14, fontweight="bold", y=1.02, color="#0F172A")

    # (a) Daily test RMSE across the held-out week (strictly chronological order!)
    tmp = test_df[["timestamp"]].copy()
    tmp["date_obj"] = tmp["timestamp"].dt.date
    tmp["date"] = tmp["timestamp"].dt.strftime("%b %d")
    y_arr = np.asarray(y_test)
    for key, label, col, ls, mk in [
        ("Linear Regression (clipped)", "Linear Regression", PALETTE["linear"], "--", "^"),
        ("SVR (RBF)", "SVR (RBF)", PALETTE["svr"], "-.", "s"),
        ("Decision Tree", "Decision Tree ★", PALETTE["tree"], "-", "o"),
    ]:
        tmp["ae"] = (y_arr - preds[key]) ** 2
        daily = tmp.groupby("date_obj", sort=True)["ae"].apply(lambda s: np.sqrt(s.mean()))
        ax1.plot(range(len(daily)), daily.values, marker=mk, lw=2.3, ls=ls, color=col, label=label)
    date_labels = [d.strftime("%b %d") for d in sorted(tmp["date_obj"].unique())]
    ax1.set_xticks(range(len(date_labels)))
    ax1.set_xticklabels(date_labels, rotation=20)
    ax1.set_ylabel("Daily Test RMSE (lower is better)")
    ax1.set_title("(a) Daily Test RMSE Across Held-Out Week (Jan 25 – Feb 01)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.52), fontsize=9.2)
    _despine(ax1)

    # (b) Surge detection accuracy (>1.05) & Accuracy within ±5%
    models = ["Linear\nRegression", "Decision\nTree ★", "SVR\n(RBF)"]
    pkeys = ["Linear Regression (clipped)", "Decision Tree", "SVR (RBF)"]
    acc5 = [float((np.abs((y_arr - preds[k]) / y_arr) <= ACCURACY_TOLERANCE).mean() * 100) for k in pkeys]
    sdet = [float((((y_arr > 1.05) == (preds[k] > 1.05)).mean()) * 100) for k in pkeys]
    x = np.arange(len(models))
    w = 0.35
    b1 = ax2.bar(x - w / 2, acc5, width=w, color=[PALETTE["linear"], PALETTE["tree"], PALETTE["svr"]], edgecolor="#0F172A", lw=0.7, alpha=0.92, label="Within ±5% error")
    b2 = ax2.bar(x + w / 2, sdet, width=w, color=["#FDE68A", "#A7F3D0", "#BFDBFE"], edgecolor="#0F172A", lw=0.7, label="Surge detection (>1.05)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(60, 113)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Business Accuracy: ±5% Tolerance & Surge Detection")
    ax2.legend(loc="upper left", fontsize=9)
    _despine(ax2)

    fig.tight_layout()
    return _save_fig(fig, path)


def plot_16_learned_surge_curves(
    df: pd.DataFrame,
    lr_model,
    dt_model,
    svr_model,
    features: list[str] = FEATURES,
    path: Path | None = None,
) -> Path:
    """Figure 16: Learned surge curves for all 3 models overlaid on real data (Clear vs Rain)."""
    path = path or IMAGES_DIR / "fig16_learned_surge_curves.png"
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    fig.suptitle(
        "How Each Model Learns the True Surge Curve (Supply = 20, Temp = 13°C, Weekday)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    ratio_grid = np.linspace(0.2, 1.84, 200)
    for ax, rain_val, title in [(axes[0], 0, "(a) Clear Weather (rain = 0)"), (axes[1], 1, "(b) Rainy Weather (rain = 1)")]:
        sub = df[df["rain"] == rain_val].sample(min(2000, len(df[df["rain"] == rain_val])), random_state=RANDOM_STATE)
        ax.scatter(sub["demand_supply_ratio"], sub[TARGET], s=7, alpha=0.18, color="#94A3B8", edgecolors="none", label="Actual observations")

        grid_df = pd.DataFrame(
            {
                "demand_supply_ratio": ratio_grid,
                "rain": rain_val,
                "temp_c": 13.0,
                "log_demand": np.log1p(ratio_grid * 20.0),
                "log_supply": np.full_like(ratio_grid, np.log1p(20.0)),
                "is_weekend": 0,
            }
        )[features]

        y_lr = np.clip(lr_model.predict(grid_df), 1.0, None)
        y_dt = np.clip(dt_model.predict(grid_df), 1.0, None)
        y_svr = np.clip(svr_model.predict(grid_df), 1.0, None)

        ax.plot(ratio_grid, y_lr, color=PALETTE["linear"], lw=2.6, ls="--", label="Linear Regression (clipped)")
        ax.plot(ratio_grid, y_dt, color=PALETTE["tree"], lw=2.8, label="Decision Tree ★")
        ax.plot(ratio_grid, y_svr, color=PALETTE["svr"], lw=2.4, ls="-.", label="SVR (RBF)")
        ax.axvline(1.0, color="#64748B", ls=":", lw=1.3)
        ax.set_title(title)
        ax.set_xlabel("Demand / Supply Ratio")
        ax.set_xlim(0.18, 1.88)
        ax.set_ylim(0.96, 1.74)
        ax.legend(loc="upper left", fontsize=9.2)
        _despine(ax)

    axes[0].set_ylabel("Predicted Surge Multiplier (×)")
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_17_accuracy_vs_efficiency(efficiency_df: pd.DataFrame, path: Path | None = None) -> Path:
    """Figure 17: Multi-panel efficiency & trade-off bar charts (Train Time, Batch Inference, Model Size)."""
    path = path or IMAGES_DIR / "fig17_accuracy_vs_efficiency_tradeoff.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    fig.suptitle(
        "Production Efficiency Benchmarks: Why Decision Tree Wins on Both Accuracy & Speed",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color="#0F172A",
    )

    sub = efficiency_df[efficiency_df["Model"].isin(["Linear Regression", "Decision Tree", "SVR (RBF)"])].copy()
    names = ["Linear\nRegression", "Decision\nTree ★", "SVR\n(RBF)"]
    colors = [PALETTE["linear"], PALETTE["tree"], PALETTE["svr"]]

    # (a) Training time (log scale)
    ax = axes[0]
    vals = sub["Train Time (s)"].values
    bars = ax.bar(names, vals, color=colors, edgecolor="#0F172A", lw=0.8, width=0.55)
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.3f}s" if v < 1 else f"{v:.1f}s", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0.01, max(vals) * 4)
    ax.set_ylabel("Seconds (log scale)")
    ax.set_title("(a) Full Training Time (57,418 rows)")
    _despine(ax)

    # (b) Batch inference time for 14,081 test rows (log scale)
    ax = axes[1]
    vals = sub["Batch Inference (ms)"].values
    bars = ax.bar(names, vals, color=colors, edgecolor="#0F172A", lw=0.8, width=0.55)
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.1f} ms", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0.2, max(vals) * 4)
    ax.set_ylabel("Milliseconds (log scale)")
    ax.set_title("(b) Test-Set Inference (14,081 rows)")
    _despine(ax)

    # (c) Saved model size (KB, log scale)
    ax = axes[2]
    vals = sub["Model Size (KB)"].values
    bars = ax.bar(names, vals, color=colors, edgecolor="#0F172A", lw=0.8, width=0.55)
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        lbl = f"{v:.1f} KB" if v < 1000 else f"{v / 1024:.2f} MB"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, lbl, ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0.5, max(vals) * 4)
    ax.set_ylabel("Disk Size in KB (log scale)")
    ax.set_title("(c) Serialized Model Artifact Size")
    _despine(ax)

    fig.tight_layout()
    return _save_fig(fig, path)


# ===========================================================================
# Backward-compatible plot wrappers (keep existing callers & tests happy)
# ===========================================================================
def plot_predictions_vs_actual(y_true, y_pred, path: Path | None = None) -> Path:
    path = path or IMAGES_DIR / "svr_predictions_vs_actual.png"
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(y_true, y_pred, s=7, alpha=0.25, color=PALETTE["svr"], edgecolors="none")
    lims = [1.0, max(float(np.max(y_true)), float(np.max(y_pred)))]
    ax.plot(lims, lims, color=PALETTE["danger"], ls="--", lw=2.0, label="Perfect prediction")
    ax.set_xlabel("Actual surge multiplier")
    ax.set_ylabel("Predicted surge multiplier")
    ax.set_title("SVR (RBF): Predicted vs Actual (test set)")
    ax.legend()
    _despine(ax)
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_error_distribution(y_true, y_pred, path: Path | None = None) -> Path:
    path = path or IMAGES_DIR / "svr_error_distribution.png"
    errors = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hist(errors, bins=60, color=PALETTE["svr"], alpha=0.85, edgecolor="white")
    ax.axvline(0, color=PALETTE["danger"], ls="--", lw=2.0)
    ax.set_xlabel("Error (actual − predicted)")
    ax.set_ylabel("Number of rows")
    ax.set_title("SVR (RBF): Residual Distribution (test set)")
    _despine(ax)
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_model_comparison(scores: dict, path: Path | None = None) -> Path:
    return plot_10_model_comparison_bars(scores, path=path or IMAGES_DIR / "model_comparison_r2.png")


def plot_target_distribution(df, target: str, path: Path | None = None) -> Path:
    path = path or IMAGES_DIR / "target_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hist(df[target], bins=60, color=PALETTE["svr"], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Surge multiplier")
    ax.set_ylabel("Number of rows")
    ax.set_title("Target Distribution: Surge Multiplier")
    _despine(ax)
    fig.tight_layout()
    return _save_fig(fig, path)


def plot_demand_supply_relationship(df, path: Path | None = None) -> Path:
    return plot_04_demand_supply_vs_surge(df, path=path or IMAGES_DIR / "demand_supply_vs_surge.png")


def plot_correlation_heatmap(df, path: Path | None = None) -> Path:
    return plot_05b_correlation_heatmap(df, path=path or IMAGES_DIR / "correlation_heatmap.png")


def save_scores(scores: dict, filename: str = "model_scores.csv") -> Path:
    """Save full metric table to `docs/results/`."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    metrics_frame(scores).round(6).to_csv(path)
    return path


def compute_baselines(X_train, y_train, X_test, y_test, predict_fn) -> dict:
    """Compute Mean Baseline and Linear Regression train/test scores."""
    mean_tr = np.full(len(y_train), float(np.mean(y_train)))
    mean_te = np.full(len(y_test), float(np.mean(y_train)))
    scores = {
        "Mean baseline | train": get_metrics(y_train, mean_tr),
        "Mean baseline | test": get_metrics(y_test, mean_te),
    }
    lr = build_linear_regression()
    lr.fit(X_train, y_train)
    scores["Linear Regression (raw) | train"] = get_metrics(y_train, lr.predict(X_train))
    scores["Linear Regression (raw) | test"] = get_metrics(y_test, lr.predict(X_test))
    scores["Linear Regression (clipped) | train"] = get_metrics(y_train, predict_fn(lr, X_train))
    scores["Linear Regression (clipped) | test"] = get_metrics(y_test, predict_fn(lr, X_test))
    return scores


def accuracy_summary(y_train, train_pred, y_test, test_pred, tolerance: float = ACCURACY_TOLERANCE) -> dict:
    return {
        "train_accuracy": float((np.abs((np.asarray(y_train) - np.asarray(train_pred)) / np.asarray(y_train)) <= tolerance).mean()),
        "test_accuracy": float((np.abs((np.asarray(y_test) - np.asarray(test_pred)) / np.asarray(y_test)) <= tolerance).mean()),
    }


# ===========================================================================
# Deep Evaluation Helpers (CV, Regimes, Feature Importance, Efficiency)
# ===========================================================================
def run_chronological_cv(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    target: str = TARGET,
    n_splits: int = 4,
    svr_sample_rows: int = FAST_MODE_ROWS,
) -> pd.DataFrame:
    """Run expanding-window chronological CV across all three models."""
    rows = []
    for fold, tr_df, val_df in chronological_cv_splits(df, n_splits=n_splits):
        X_tr, y_tr = tr_df[features], tr_df[target]
        X_val, y_val = val_df[features], val_df[target]

        # Linear Regression (clipped)
        lr = build_linear_regression().fit(X_tr, y_tr)
        m_lr = get_metrics(y_val, predict_surge(lr, X_val))
        # Decision Tree
        dt = build_decision_tree().fit(X_tr, y_tr)
        m_dt = get_metrics(y_val, predict_surge(dt, X_val))
        # SVR (RBF, trained on deterministic subsample per fold for feasible CV speed)
        tr_samp = sample_fit_rows(tr_df, n=svr_sample_rows, random_state=RANDOM_STATE)
        svr = build_svr_pipeline().fit(tr_samp[features], tr_samp[target])
        m_svr = get_metrics(y_val, predict_surge(svr, X_val))

        for name, m in [("Linear Regression (clipped)", m_lr), ("Decision Tree", m_dt), ("SVR (RBF, 8k fit)", m_svr)]:
            rows.append({"Fold": fold, "Model": name, "Train_Rows": len(tr_df), "Val_Rows": len(val_df), "Val_Start": str(val_df["timestamp"].min()), "Val_End": str(val_df["timestamp"].max()), "R2": round(m["R2"], 5), "RMSE": round(m["RMSE"], 5), "MAE": round(m["MAE"], 5), "Acc5_pct": round(m["Acc5_pct"], 3)})
    return pd.DataFrame(rows)


def compute_regime_errors(test_df: pd.DataFrame, y_test: pd.Series, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute RMSE & MAE broken down by weather and demand/supply ratio regime."""
    rows = []
    y_arr = np.asarray(y_test)
    for rain_val, wlabel in [(0, "Clear (rain = 0)"), (1, "Rain (rain = 1)")]:
        mask = (test_df["rain"] == rain_val).values
        for mname, yp in preds.items():
            rows.append({
                "Dimension": "Weather",
                "Regime": wlabel,
                "Model": mname,
                "Count": int(mask.sum()),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_arr[mask], yp[mask]))), 5),
                "MAE": round(float(mean_absolute_error(y_arr[mask], yp[mask])), 5),
                "R2": round(float(r2_score(y_arr[mask], yp[mask])), 5),
            })

    bins = [0.0, 0.85, 1.05, 1.40, 2.5]
    rlabels = ["Surplus (≤ 0.85)", "Kink (0.85–1.05)", "Moderate (1.05–1.40)", "High Surge (> 1.40)"]
    rb = pd.cut(test_df["demand_supply_ratio"], bins=bins, labels=rlabels)
    for lbl in rlabels:
        mask = (rb == lbl).values
        for mname, yp in preds.items():
            rows.append({
                "Dimension": "Demand/Supply Ratio",
                "Regime": lbl,
                "Model": mname,
                "Count": int(mask.sum()),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_arr[mask], yp[mask]))), 5),
                "MAE": round(float(mean_absolute_error(y_arr[mask], yp[mask])), 5),
                "R2": round(float(r2_score(y_arr[mask], yp[mask])), 5),
            })
    return pd.DataFrame(rows)


def compute_daily_errors(test_df: pd.DataFrame, y_test: pd.Series, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute daily test RMSE & MAE across each calendar day in the test period."""
    tmp = pd.DataFrame({"date": test_df["timestamp"].dt.strftime("%Y-%m-%d"), "y_true": np.asarray(y_test)})
    for mname, yp in preds.items():
        tmp[f"se_{mname}"] = (tmp["y_true"] - yp) ** 2
        tmp[f"ae_{mname}"] = np.abs(tmp["y_true"] - yp)
    rows = []
    for d, g in tmp.groupby("date", sort=True):
        row = {"date": d, "rows": int(len(g))}
        for mname in preds:
            row[f"RMSE_{mname}"] = round(float(np.sqrt(g[f"se_{mname}"].mean())), 5)
            row[f"MAE_{mname}"] = round(float(g[f"ae_{mname}"].mean()), 5)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_svr_permutation_importance(
    svr_model,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    features: list[str] = FEATURES,
    sample_size: int = 2500,
) -> dict[str, float]:
    """Compute permutation importance (R² drop) for SVR on a deterministic test sample."""
    X_s = X_val.sample(min(sample_size, len(X_val)), random_state=RANDOM_STATE)
    y_s = y_val.loc[X_s.index]
    res = permutation_importance(
        svr_model,
        X_s,
        y_s,
        scoring="r2",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return {f: round(float(v), 5) for f, v in zip(features, res.importances_mean)}


def save_json(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
