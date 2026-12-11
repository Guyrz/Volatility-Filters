import pandas as pd

from src.data import log_returns
from src.filters import sma, ema, butterworth, sma_cutoff, ema_alpha, butter_wn

N = 20
W_C = sma_cutoff(N)


def test_ema_matches_pandas():
    # Our EMA loop must match pandas' built-in EMA (same recursion, y_0 = x_0).
    x = log_returns("SPY") ** 2
    alpha = ema_alpha(W_C)
    diff = (ema(x, alpha) - x.ewm(alpha=alpha, adjust=False).mean()).abs().max()
    assert diff < 1e-12


def test_causality():
    # Changing the last 10 inputs must not change any earlier output.
    x = log_returns("SPY") ** 2
    x_changed = x.copy()
    x_changed.iloc[-10:] = x_changed.iloc[-10:] * 100
    filters = (
        lambda s: sma(s, N),
        lambda s: ema(s, ema_alpha(W_C)),
        lambda s: butterworth(s, butter_wn(W_C)),
    )
    for f in filters:
        y, y_changed = f(x), f(x_changed)
        pd.testing.assert_series_equal(y.iloc[:-10], y_changed.iloc[:-10])
        assert (y.iloc[-10:] != y_changed.iloc[-10:]).all()