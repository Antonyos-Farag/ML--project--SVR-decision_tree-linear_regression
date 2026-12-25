"""Chronological, leak-free time-based splitting utilities.

The dataset is a time series of hourly zone observations. Splitting randomly
would leak future hours into the training set. Instead, we split on sorted
*unique timestamps* so all zones for any given hour remain strictly on the
same side of the cutoff:

    hours = np.sort(df["timestamp"].unique())
    cut   = hours[int(len(hours) * 0.8)]
    train = df[df["timestamp"] <  cut]
    test  = df[df["timestamp"] >= cut]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import RANDOM_STATE, TEST_SIZE


def time_based_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split chronologically into (train, test, cutoff_timestamp)."""
    hours = np.sort(df[timestamp_col].unique())
    cut = pd.Timestamp(hours[int(len(hours) * (1 - test_size))])
    train = df[df[timestamp_col] < cut]
    test = df[df[timestamp_col] >= cut]
    assert train[timestamp_col].max() < test[timestamp_col].min(), "Temporal overlap detected!"
    return train, test, cut


def train_val_split(
    train: pd.DataFrame,
    val_size: float = TEST_SIZE,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Inner chronological validation split carved from the training period."""
    hours = np.sort(train[timestamp_col].unique())
    cut = pd.Timestamp(hours[int(len(hours) * (1 - val_size))])
    fit_part = train[train[timestamp_col] < cut]
    val_part = train[train[timestamp_col] >= cut]
    assert fit_part[timestamp_col].max() < val_part[timestamp_col].min(), "Validation overlap!"
    return fit_part, val_part, cut


def sample_fit_rows(
    df: pd.DataFrame,
    n: int = 8_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return a deterministic random sample of rows (used for fast SVR tuning)."""
    return df.sample(min(n, len(df)), random_state=random_state)


def chronological_cv_splits(
    df: pd.DataFrame,
    n_splits: int = 4,
    timestamp_col: str = "timestamp",
):
    """Yield (fold_idx, train_df, val_df) using expanding-window TimeSeriesSplit on unique hours."""
    unique_hours = np.sort(df[timestamp_col].unique())
    tss = TimeSeriesSplit(n_splits=n_splits)
    for fold, (tr_idx, te_idx) in enumerate(tss.split(unique_hours), start=1):
        tr_hours = set(unique_hours[tr_idx])
        te_hours = set(unique_hours[te_idx])
        train_df = df[df[timestamp_col].isin(tr_hours)]
        val_df = df[df[timestamp_col].isin(te_hours)]
        assert train_df[timestamp_col].max() < val_df[timestamp_col].min()
        yield fold, train_df, val_df
