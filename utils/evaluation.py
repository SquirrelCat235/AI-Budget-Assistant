"""Model evaluation utilities.

Provides MAE, RMSE, R² computation and a helper to compare two models
and determine the best performer (ranked primarily by RMSE).
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    """R² (coefficient of determination).  Returns ``None`` if undefined."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return None
    return float(1 - ss_res / ss_tot)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    include_r2: bool = True,
) -> Dict[str, Optional[float]]:
    """Return a dict of evaluation metrics for a single model."""
    metrics: Dict[str, Optional[float]] = {
        "MAE": compute_mae(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
    }
    if include_r2:
        metrics["R²"] = compute_r2(y_true, y_pred)
    return metrics


def compare_models(
    lr_metrics: Dict[str, Optional[float]],
    lstm_metrics: Optional[Dict[str, Optional[float]]] = None,
) -> pd.DataFrame:
    """Build a comparison DataFrame and indicate the best model (by RMSE).

    Parameters
    ----------
    lr_metrics : dict
        Metrics dict for Linear Regression (must contain 'RMSE').
    lstm_metrics : dict or None
        Metrics dict for LSTM.  If ``None``, only LR is shown.

    Returns
    -------
    pd.DataFrame with columns = model names, index = metric names,
    plus a 'Best' annotation column.
    """
    data = {"Linear Regression": lr_metrics}
    if lstm_metrics is not None:
        data["LSTM"] = lstm_metrics

    df = pd.DataFrame(data)

    # Format floats, keep None as "N/A"
    def _fmt(v):
        if v is None:
            return "N/A"
        if isinstance(v, float):
            import math
            if math.isnan(v):
                return "N/A"
            return f"{v:.4f}"
        return str(v)

    df = df.map(_fmt)

    # Determine best model by RMSE (lower is better)
    best_model = "Linear Regression"
    if lstm_metrics is not None:
        lr_rmse = lr_metrics.get("RMSE", float("inf"))
        lstm_rmse = lstm_metrics.get("RMSE", float("inf"))
        if lstm_rmse is not None and lr_rmse is not None and lstm_rmse < lr_rmse:
            best_model = "LSTM"

    return df, best_model
