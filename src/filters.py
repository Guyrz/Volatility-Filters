import pandas as pd
from scipy.signal import butter, lfilter
import numpy as np
from scipy.optimize import brentq


def sma(x: pd.Series, N: int) -> pd.Series:
    """The input is the squared log returns r^2. We take the average of the daily
    squared log returns over the last N days (N = 20, about 1 month of trading).
    The output is an estimation of recent variance; its square root is the volatility.
    The first N-1 outputs are NaN because they don't have N days of history yet
    (pandas' default until the window is full). Equal weight for the last N days,
    zero weight for older days (FIR)."""
    return x.rolling(window=N).mean()


def ema(x: pd.Series, alpha: float) -> pd.Series:
    """The input is the squared log returns r^2. The output is an estimation of recent
    variance, given by recursion: it only uses the input of today and the output
    (estimation) of yesterday: y_t = alpha*x_t + (1-alpha)*y_{t-1}.
    Each day multiplies the weight of older inputs by (1-alpha), so recent days weigh
    more and older days fade but never fully drop out (IIR), unlike the sma's hard
    N-day cutoff. alpha is chosen by ema_alpha() to match the sma's cutoff."""
    y = [x.iloc[0]]                 # starting value: y_0 = x_0
    for t in range(1, len(x)):
        y.append(alpha * x.iloc[t] + (1 - alpha) * y[t - 1])
    return pd.Series(y, index=x.index)

def butterworth(x: pd.Series, Wn: float) -> pd.Series:
    """The input is the squared log returns r^2; the output is an estimation of recent
    variance. Each day uses today's and the last 2 inputs and the last 2 outputs (2nd-order IIR).
    butter(2, Wn) designs the filter from the order and the cutoff Wn (a fraction of Nyquist)
    and returns the weights b (on inputs) and a (on outputs). lfilter runs the difference
    equation forward over the days. Never filtfilt: it also runs backward, so day t would
    depend on future inputs, which isn't causal. lfilter assumes zeros before day 0, so the
    first weeks are too low (silent start-up transient)."""
    b, a = butter(2, Wn)            # design: order 2, cutoff Wn (fraction of Nyquist)
    y = lfilter(b, a, x.to_numpy()) # run forward in time only: causal
    return pd.Series(y, index=x.index)

def sma_cutoff(N: int) -> float:
    """-3 dB cutoff of the N-day SMA in radians per day: the frequency where
    1/sqrt(2) of a wave's swing survives. Found by numerical search."""
    survives = lambda w: abs(np.sin(N * w / 2) / (N * np.sin(w / 2)))
    return brentq(lambda w: survives(w) - 1 / np.sqrt(2), 1e-6, 2 * np.pi / N)


def ema_alpha(w_c: float) -> float:
    """EMA weight alpha whose -3 dB cutoff is w_c (rad/day): solved by hand from
    'survives at w_c = 1/sqrt(2)', so no search is needed."""
    c = 1 - np.cos(w_c)
    return -c + np.sqrt(c ** 2 + 2 * c)


def butter_wn(w_c: float) -> float:
    """Butterworth Wn for a -3 dB cutoff w_c (rad/day). scipy's Wn already is the
    -3 dB point, as a fraction of Nyquist (pi rad/day), so only a unit change."""
    return w_c / np.pi


def clip_variance(y: pd.Series, floor: float = 1e-10):
    """A variance can't be negative, but the Butterworth's overshoot can push its output
    below zero. Replace every value below a tiny positive floor with the floor, and
    return the clipped Series together with how many days were clipped."""
    n_clipped = int((y < floor).sum())
    return y.clip(lower=floor), n_clipped