"""Walk-forward volatility forecasting."""
import numpy as np
import pandas as pd


def realized_variance(r: pd.Series, h: int = 5) -> pd.Series:
    """Target: the average squared return over the next h days (t+1 to t+h).
    shift(-k) pulls day t+k's value into row t. The last h rows are NaN."""
    future = [r.shift(-k) ** 2 for k in range(1, h + 1)]
    return sum(future) / h


def fit_line(y: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares line target ~ b0 + b1*y (same estimator as ML Ex1).
    The column of ones gives the line its intercept b0. Returns [b0, b1]."""
    X = np.column_stack([np.ones(len(y)), y])
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    return beta


def historical_variance(r: pd.Series) -> pd.Series:
    """Baseline: the average of r^2 over all days up to and including t (causal).
    expanding() is a window that starts on day 0 and grows by one day each row."""
    return (r ** 2).expanding().mean()


def walk_forward(y: pd.Series, target: pd.Series, train: int = 756,
                 step: int = 21, h: int = 5):
    """Out-of-sample forecasts of target from the filter output y, made as in real time.
    At each block start t0: fit the line on days 0..t0-h (their target is complete by
    day t0), forecast days t0..t0+step-1 with it, move ahead step days, repeat.
    Returns the forecasts (NaN before the first block) and, per block,
    (last training day, first forecast day) as positions, for the alignment test."""
    y_np, target_np = y.to_numpy(), target.to_numpy()
    forecast = np.full(len(y), np.nan)
    blocks = []
    for t0 in range(train, len(y), step):
        days = np.arange(0, t0 - h + 1)       # training days 0..t0-h
        days = days[~np.isnan(y_np[days]) & ~np.isnan(target_np[days])]
        beta = fit_line(y_np[days], target_np[days])
        block = np.arange(t0, min(t0 + step, len(y)))     # the next step days
        forecast[block] = beta[0] + beta[1] * y_np[block]
        blocks.append((days[-1], t0))
    return pd.Series(forecast, index=y.index), blocks