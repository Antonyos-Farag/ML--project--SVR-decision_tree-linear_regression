"""Data loading, validation, and feature engineering.

Every transformation mirrors the exact preprocessing used across all three
model scripts (`linear_regression.py`, `decision_tree.py`, and `svr.py`) and
the Flask web application (`app/flask_app.py`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PATH, DATA_START_DATE, FEATURES


def load_raw_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw pricing dataset CSV."""
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, filter to >= 2023-01-01, and build the 6 model features.

    Steps applied identically to all three models:
    1. Parse `hour` into `timestamp` and drop rows before `2023-01-01`.
    2. Convert Kelvin `temp` to Celsius (`temp_c`).
    3. Compute `demand_supply_ratio = demand / supply`.
    4. Apply `log1p` compression to `demand` and `supply`.
    5. Create binary weekend indicator (`is_weekend = (day_of_week >= 5)`).
    6. Drop redundant raw columns (`hour`, `temp`, `is_rainy`, `weather_main`).
    """
    df = df.copy()

    df["timestamp"] = pd.to_datetime(df["hour"], errors="coerce")
    df = df[df["timestamp"] >= DATA_START_DATE].copy()

    df["temp_c"] = df["temp"] - 273.15
    df["demand_supply_ratio"] = df["demand"] / df["supply"]
    df["log_demand"] = np.log1p(df["demand"])
    df["log_supply"] = np.log1p(df["supply"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df = df.drop(
        columns=["hour", "temp", "is_rainy", "weather_main"],
        errors="ignore",
    )
    return df


def load_and_prepare(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and return the fully engineered dataframe."""
    return engineer_features(load_raw_data(path))


def validate_dataset(df: pd.DataFrame, features: list[str] | None = None, target: str = "surge_multiplier_noisy") -> None:
    """Run strict data-integrity assertions before modeling."""
    features = features or FEATURES
    assert df["timestamp"].notna().all(), "Some timestamps failed to parse."
    assert (df["supply"] > 0).all(), "Supply must be strictly greater than 0."
    assert not df[features].isna().any().any(), "NaN values found in model features."
    assert not df[target].isna().any(), "NaN values found in target column."


def build_feature_row(
    demand: float,
    supply: float,
    temp_c: float,
    rain: int,
    is_weekend: int,
) -> pd.DataFrame:
    """Reconstruct the exact 6-feature DataFrame expected by all trained models."""
    if supply <= 0:
        raise ValueError("supply must be greater than 0.")
    if demand < 0:
        raise ValueError("demand cannot be negative.")
    if rain not in (0, 1):
        raise ValueError("rain must be 0 or 1.")
    if is_weekend not in (0, 1):
        raise ValueError("is_weekend must be 0 or 1.")

    return pd.DataFrame(
        [
            {
                "demand_supply_ratio": float(demand) / float(supply),
                "rain": int(rain),
                "temp_c": float(temp_c),
                "log_demand": float(np.log1p(demand)),
                "log_supply": float(np.log1p(supply)),
                "is_weekend": int(is_weekend),
            }
        ]
    )[FEATURES]


def split_features_target(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) using the configured or supplied feature list and target."""
    from src.config import TARGET

    features = features or FEATURES
    target = target or TARGET
    return df[features], df[target]


def dataset_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
    """Compute descriptive statistics for documentation and reporting."""
    target = "surge_multiplier_noisy"
    return {
        "raw_rows": int(len(df_raw)),
        "clean_rows": int(len(df_clean)),
        "removed_legacy_rows": int(len(df_raw) - len(df_clean)),
        "unique_zones": int(df_clean["zone_id"].nunique()),
        "unique_hours": int(df_clean["timestamp"].nunique()),
        "start_timestamp": str(df_clean["timestamp"].min()),
        "end_timestamp": str(df_clean["timestamp"].max()),
        "missing_values_total": int(df_raw.isna().sum().sum()),
        "rainy_hours": int((df_clean["rain"] == 1).sum()),
        "clear_hours": int((df_clean["rain"] == 0).sum()),
        "target_mean": float(df_clean[target].mean()),
        "target_std": float(df_clean[target].std()),
        "target_median": float(df_clean[target].median()),
        "target_min": float(df_clean[target].min()),
        "target_max": float(df_clean[target].max()),
        "pct_exactly_one": float((df_clean[target] == 1.0).mean() * 100),
        "demand_min": int(df_clean["demand"].min()),
        "demand_max": int(df_clean["demand"].max()),
        "supply_min": int(df_clean["supply"].min()),
        "supply_max": int(df_clean["supply"].max()),
        "ratio_min": float(df_clean["demand_supply_ratio"].min()),
        "ratio_max": float(df_clean["demand_supply_ratio"].max()),
        "temp_c_min": float(df_clean["temp_c"].min()),
        "temp_c_max": float(df_clean["temp_c"].max()),
    }
