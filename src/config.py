"""Central configuration: paths, features, model hyperparameters, and palette.

Every constant lives in one place so the training scripts, evaluation suite,
CLI, Flask web application, Streamlit app, and tests all share identical
definitions and reproducibility guarantees.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "pricing_dataset.csv"

MODEL_DIR = ROOT_DIR / "models"
LINEAR_MODEL_PATH = MODEL_DIR / "linear_regression_model.pkl"
TREE_MODEL_PATH = MODEL_DIR / "decision_tree_surge_model.joblib"
SVR_MODEL_PATH = MODEL_DIR / "svr_demand_surge_model.joblib"
MODEL_PATH = SVR_MODEL_PATH  # backward-compatible alias

SCRIPTS_DIR = ROOT_DIR / "scripts"

DOCS_DIR = ROOT_DIR / "docs"
RESULTS_DIR = DOCS_DIR / "results"
IMAGES_DIR = DOCS_DIR / "images"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"

# ---------------------------------------------------------------------------
# Data window
# ---------------------------------------------------------------------------
# Raw CSV spans 2008-12-31 to 2023-02-01, but only January 2023 is a dense,
# continuous hourly signal. Filtering >= 2023-01-01 removes 35 sparse legacy rows.
DATA_START_DATE = "2023-01-01"

# ---------------------------------------------------------------------------
# Features & target (shared across all three models & the web app)
# ---------------------------------------------------------------------------
FEATURES = [
    "demand_supply_ratio",
    "rain",
    "temp_c",
    "log_demand",
    "log_supply",
    "is_weekend",
]
TARGET = "surge_multiplier_noisy"

# ---------------------------------------------------------------------------
# Reproducibility & split settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 0
TREE_RANDOM_STATE = 42
TEST_SIZE = 0.2          # last 20% of unique chronological hours -> test set
FAST_MODE_ROWS = 8_000   # subsample used by SVR tuning and --fast mode

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
SVR_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "epsilon": 0.02,
    "gamma": "scale",
    "cache_size": 1000,
}

TREE_PARAMS = {
    "max_depth": 8,
    "min_samples_leaf": 20,
    "random_state": TREE_RANDOM_STATE,
}

TUNING_GRID = {
    "C": [0.5, 1.0, 5.0],
    "epsilon": [0.01, 0.02, 0.05],
}

TREE_TUNING_GRID = {
    "max_depth": [3, 5, 6, 8, 10, 12, None],
    "min_samples_leaf": [5, 20, 50],
}

# ---------------------------------------------------------------------------
# Domain constraints & evaluation constants
# ---------------------------------------------------------------------------
ACCURACY_TOLERANCE = 0.05     # within +/- 5% relative error
SURGE_THRESHOLD = 1.05       # binary surge-event threshold
MIN_SURGE = 1.0              # surge multiplier can never drop below 1.0

# Observed valid training ranges (used for extrapolation warnings)
TRAINING_BOUNDS = {
    "ratio_min": 0.2,
    "ratio_max": 1.86,
    "supply_min": 5,
    "demand_max": 700,
    "temp_min": -5.0,
    "temp_max": 35.0,
}

METRIC_NAMES = ["MSE", "RMSE", "MAE", "R2", "MAPE", "Acc5", "SurgeDet"]

# Consistent, colorblind-friendly visual palette across all charts
PALETTE = {
    "baseline": "#94A3B8",   # Slate gray
    "linear": "#D97706",     # Warm amber
    "tree": "#059669",       # Emerald green (winner)
    "svr": "#2563EB",        # Royal blue
    "rain": "#2563EB",       # Rain accent
    "clear": "#F59E0B",      # Clear accent
    "accent": "#7C3AED",     # Violet highlight
    "danger": "#DC2626",     # Red highlight / reference
    "ink": "#1E293B",        # Dark slate text
    "grid": "#E2E8F0",       # Subtle grid
}

MODEL_SPECS = {
    "tree": {
        "key": "tree",
        "label": "Decision Tree",
        "short_label": "Decision Tree",
        "model_path": TREE_MODEL_PATH,
        "code_file": "decision_tree.py",
        "clip_predictions": True,
    },
    "svr": {
        "key": "svr",
        "label": "SVR (RBF)",
        "short_label": "SVR",
        "model_path": SVR_MODEL_PATH,
        "code_file": "svr.py",
        "clip_predictions": True,
    },
    "linear": {
        "key": "linear",
        "label": "Linear Regression",
        "short_label": "Linear Reg.",
        "model_path": LINEAR_MODEL_PATH,
        "code_file": "linear_regression.py",
        "clip_predictions": True,
    },
}
