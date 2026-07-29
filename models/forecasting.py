"""Forecasting models for the AI Budget Analyzer.

Contains:
- Linear Regression monthly trend forecasting.
- LSTM (PyTorch) daily-sequence forecasting.
- Leakage-free training helpers that fit scalers only on the training set.
- Walk-forward evaluation and final retrain-then-predict workflow.
"""

import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.linear_model import LinearRegression
from typing import Tuple, Dict, Any, Optional, List

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════
# LINEAR REGRESSION
# ═══════════════════════════════════════════════════════════════════════

def predict_linear_regression(
    df: pd.DataFrame,
    num_months_pred: int,
) -> Tuple[float, float, Dict[str, float], pd.DataFrame]:
    """Original LR forecasting on monthly totals (preserved API).

    Returns (predicted_amount, trend_slope, cat_predictions, lr_monthly_totals).
    """
    monthly_totals = df.groupby('Month')['Amount'].sum().reset_index()
    monthly_totals['Month_Date'] = pd.to_datetime(monthly_totals['Month'])
    monthly_totals = monthly_totals.sort_values('Month_Date').reset_index(drop=True)

    lr_monthly_totals = monthly_totals.copy()
    if len(lr_monthly_totals) > num_months_pred:
        lr_monthly_totals = lr_monthly_totals.tail(num_months_pred).copy()

    lr_monthly_totals['Month_Index'] = np.arange(len(lr_monthly_totals))

    if len(lr_monthly_totals) < 3:
        return 0.0, 0.0, {}, lr_monthly_totals

    X = lr_monthly_totals[['Month_Index']]
    y = lr_monthly_totals['Amount']

    model = LinearRegression()
    model.fit(X, y)

    next_index = lr_monthly_totals['Month_Index'].max() + 1
    next_df = pd.DataFrame([[next_index]], columns=['Month_Index'])
    predicted_amount = max(0.0, float(model.predict(next_df)[0]))
    trend_slope = float(model.coef_[0])

    cat_predictions: Dict[str, float] = {}
    for cat in df['Category'].unique():
        cat_data = df[df['Category'] == cat].groupby('Month')['Amount'].sum().reset_index()
        cat_data = pd.merge(
            lr_monthly_totals[['Month', 'Month_Index']],
            cat_data,
            on='Month',
            how='left',
        ).fillna({'Amount': 0})

        if len(cat_data) >= 3:
            model_cat = LinearRegression()
            model_cat.fit(cat_data[['Month_Index']], cat_data['Amount'])
            cat_pred = model_cat.predict(next_df)[0]
            cat_predictions[cat] = max(0.0, float(cat_pred))

    return predicted_amount, trend_slope, cat_predictions, lr_monthly_totals


def evaluate_lr_on_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train LR on *train_df* monthly totals, predict *test_df* months.

    Scaler (Month_Index mapping) is fit only on the training set.

    Returns (y_true, y_pred) arrays aligned to test months.
    """
    train_monthly = train_df.groupby('Month')['Amount'].sum().reset_index()
    train_monthly['Month_Date'] = pd.to_datetime(train_monthly['Month'])
    train_monthly = train_monthly.sort_values('Month_Date').reset_index(drop=True)
    train_monthly['Month_Index'] = np.arange(len(train_monthly))

    test_monthly = test_df.groupby('Month')['Amount'].sum().reset_index()
    test_monthly['Month_Date'] = pd.to_datetime(test_monthly['Month'])
    test_monthly = test_monthly.sort_values('Month_Date').reset_index(drop=True)

    if len(train_monthly) < 2 or test_monthly.empty:
        return np.array([]), np.array([])

    model = LinearRegression()
    model.fit(train_monthly[['Month_Index']], train_monthly['Amount'])

    # Test indices continue from where training left off
    start_idx = train_monthly['Month_Index'].max() + 1
    test_monthly['Month_Index'] = np.arange(start_idx, start_idx + len(test_monthly))

    y_pred = model.predict(test_monthly[['Month_Index']])
    y_pred = np.maximum(y_pred, 0.0)
    y_true = test_monthly['Amount'].values

    return y_true, y_pred


# ═══════════════════════════════════════════════════════════════════════
# LSTM
# ═══════════════════════════════════════════════════════════════════════

if TORCH_AVAILABLE:
    class LSTMForecaster(nn.Module):
        def __init__(self, input_size=1, hidden_size=16, num_layers=1, output_size=1):
            super(LSTMForecaster, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.lstm(x, (h0, c0))
            out = self.fc(out[:, -1, :])
            return out


def _build_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to a contiguous daily series."""
    min_date = df['Date'].min()
    max_date = df['Date'].max()
    all_dates = pd.date_range(start=min_date, end=max_date, freq='D')
    daily = (
        df.groupby('Date')['Amount']
        .sum()
        .reindex(all_dates, fill_value=0.0)
        .reset_index()
    )
    daily.columns = ['Date', 'Amount']
    return daily


def _create_sequences(
    data: np.ndarray, seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_and_predict_lstm(
    df: pd.DataFrame,
    epochs: int = 150,
    seq_len: int = 7,
    lr: float = 0.01,
    progress_callback: Optional[Any] = None,
) -> Tuple[Optional[pd.DataFrame], pd.DataFrame, Optional[str]]:
    """Train LSTM on daily sequences and forecast next 30 days.

    The scaler (max-value normalisation) is fit on the **entire** daily
    series that is passed in.  The caller is responsible for ensuring
    ``df`` contains only the intended training window.

    Returns (pred_df, daily_data, error_message).
    """
    if not TORCH_AVAILABLE:
        return None, pd.DataFrame(), "PyTorch is not installed. Please install PyTorch to use LSTM forecasting."

    daily_data = _build_daily_series(df)

    # Scaler: fit on this training series only
    max_val = daily_data['Amount'].max()
    if max_val == 0:
        max_val = 1.0

    scaled = daily_data['Amount'].values / max_val

    X_arr, y_arr = _create_sequences(scaled, seq_len)

    if len(X_arr) < 5:
        return None, daily_data, (
            "Not enough daily data points to train the LSTM model. "
            "Please decrease 'Sequence Length' or collect more data history."
        )

    X_tensor = torch.tensor(X_arr).unsqueeze(-1)
    y_tensor = torch.tensor(y_arr).unsqueeze(-1)

    model = LSTMForecaster(input_size=1, hidden_size=16, num_layers=1, output_size=1)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()

        if progress_callback and ((epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            progress_callback((epoch + 1) / epochs, epoch + 1, epochs, loss.item())

    # Forecast next 30 days
    model.eval()
    last_sequence = list(scaled[-seq_len:])
    predictions_scaled: List[float] = []

    with torch.no_grad():
        for _ in range(30):
            seq_tensor = torch.tensor([last_sequence], dtype=torch.float32).unsqueeze(-1)
            pred = model(seq_tensor).item()
            pred = max(0.0, pred)
            predictions_scaled.append(pred)
            last_sequence.append(pred)
            last_sequence.pop(0)

    predictions = [round(p * max_val, 2) for p in predictions_scaled]

    last_date = daily_data['Date'].max()
    predicted_dates = [last_date + timedelta(days=d) for d in range(1, 31)]

    pred_df = pd.DataFrame({'Date': predicted_dates, 'Amount': predictions})
    return pred_df, daily_data, None


def evaluate_lstm_on_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 150,
    seq_len: int = 7,
    lr: float = 0.01,
    progress_callback: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
    """Train LSTM on *train_df* daily series, evaluate on *test_df* daily series.

    The scaler (max-value) is fit **only on the training daily series**.
    It is applied to the test series for evaluation.

    Returns (y_true, y_pred, error_message).
    """
    if not TORCH_AVAILABLE:
        return np.array([]), np.array([]), "PyTorch is not installed."

    train_daily = _build_daily_series(train_df)
    test_daily = _build_daily_series(test_df)

    # Scaler fit on training set only
    train_max = train_daily['Amount'].max()
    if train_max == 0:
        train_max = 1.0

    train_scaled = train_daily['Amount'].values / train_max

    X_train, y_train_arr = _create_sequences(train_scaled, seq_len)
    if len(X_train) < 5:
        return np.array([]), np.array([]), "Not enough training data for LSTM evaluation."

    X_tensor = torch.tensor(X_train).unsqueeze(-1)
    y_tensor = torch.tensor(y_train_arr).unsqueeze(-1)

    model = LSTMForecaster(input_size=1, hidden_size=16, num_layers=1, output_size=1)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
        if progress_callback and ((epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            progress_callback((epoch + 1) / epochs, epoch + 1, epochs, loss.item())

    # Evaluate: use the last seq_len of training scaled data as seed,
    # then predict step-by-step across the test period.
    model.eval()
    test_scaled = test_daily['Amount'].values / train_max  # use TRAINING scaler

    # Build a combined tail for rolling prediction
    seed = list(train_scaled[-seq_len:])
    preds_scaled: List[float] = []

    with torch.no_grad():
        for i in range(len(test_scaled)):
            seq_tensor = torch.tensor([seed], dtype=torch.float32).unsqueeze(-1)
            p = max(0.0, model(seq_tensor).item())
            preds_scaled.append(p)
            # Use ACTUAL test value (scaled) to advance the window (walk-forward)
            seed.append(test_scaled[i])
            seed.pop(0)

    y_true = test_daily['Amount'].values
    y_pred = np.array(preds_scaled) * train_max
    y_pred = np.maximum(y_pred, 0.0)

    return y_true, y_pred, None
