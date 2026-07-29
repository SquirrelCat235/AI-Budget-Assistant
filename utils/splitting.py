"""Chronological time-series splitting utilities.

Provides ``chronological_split`` which splits a date-sorted dataframe
into Train / Validation / Test sets **without any shuffling**.
"""

import pandas as pd
from typing import Dict, Tuple


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Split *df* chronologically into train / validation / test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``Date`` column and be sorted chronologically.
    train_frac, val_frac, test_frac : float
        Approximate fractions.  They are normalised internally so they
        always sum to 1.0.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
    split_summary : dict
        Human-readable summary of the split (periods and sample counts).
    """
    # Ensure chronological order
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)

    # Normalise fractions
    total = train_frac + val_frac + test_frac
    train_frac /= total
    val_frac /= total
    # test_frac is the remainder

    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    # Guarantee at least 1 sample per set when possible
    if train_end < 1:
        train_end = 1
    if val_end <= train_end:
        val_end = train_end + 1
    if val_end >= n:
        val_end = n - 1 if n > 2 else n

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    def _period_str(sub: pd.DataFrame) -> str:
        if sub.empty:
            return "N/A"
        return f"{sub['Date'].min().strftime('%Y-%m-%d')} to {sub['Date'].max().strftime('%Y-%m-%d')}"

    split_summary = {
        "training_period": _period_str(train_df),
        "validation_period": _period_str(val_df),
        "testing_period": _period_str(test_df),
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "testing_samples": len(test_df),
    }

    return train_df, val_df, test_df, split_summary
