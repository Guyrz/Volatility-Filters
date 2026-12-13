"""Metrics, volatility targeting and bootstrap."""
import numpy as np

def autocorr(x, max_lag=20):
    # Sample autocorrelation rho(k), k = 1..max_lag, exactly as defined in the plan.
    # Shows how strongly today's value is linearly related to the value k days earlier.
    d = x.to_numpy() - x.mean()
    denom = np.sum(d ** 2)
    return np.array([np.sum(d[k:] * d[:-k]) / denom for k in range(1, max_lag + 1)])


def r2_oos(target, forecast, baseline):
    """Out-of-sample R^2 = 1 - (filter's squared error) / (baseline's squared error),
    over the days where all three exist. Positive = the filter beats the baseline."""
    ok = target.notna() & forecast.notna() & baseline.notna()
    sse_forecast = ((target - forecast)[ok] ** 2).sum()
    sse_baseline = ((target - baseline)[ok] ** 2).sum()
    return 1 - sse_forecast / sse_baseline