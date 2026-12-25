"""Surge Pricing Prediction with Machine Learning.

A clean, modular, fully reproducible machine-learning package comparing three
regression algorithms — Linear Regression, Decision Tree Regression, and
Support Vector Regression (SVR, RBF kernel) — for predicting ride-hailing
surge multipliers from demand, supply, weather, and calendar features, paired
with an interactive Flask Web GUI and Streamlit dashboard.
"""

from src.config import (
    DATA_PATH,
    FEATURES,
    LINEAR_MODEL_PATH,
    MODEL_PATH,
    MODEL_SPECS,
    PALETTE,
    RANDOM_STATE,
    SVR_MODEL_PATH,
    SVR_PARAMS,
    TARGET,
    TREE_MODEL_PATH,
    TREE_PARAMS,
)

__all__ = [
    "FEATURES",
    "TARGET",
    "RANDOM_STATE",
    "SVR_PARAMS",
    "TREE_PARAMS",
    "MODEL_SPECS",
    "PALETTE",
    "DATA_PATH",
    "LINEAR_MODEL_PATH",
    "TREE_MODEL_PATH",
    "SVR_MODEL_PATH",
    "MODEL_PATH",
]

__version__ = "2.0.0"
