"""Regenerate every figure and number in the project from the cached CSVs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from src.data import TICKERS, load, log_returns
from src.evaluate import autocorr, r2_oos
from src.forecast import realized_variance, historical_variance, walk_forward
from scipy.signal import butter, freqz
from src.filters import sma, ema, butterworth, sma_cutoff, ema_alpha, butter_wn, clip_variance

FIG_DIR = Path(__file__).resolve().parent / "figures"

def plot_price_and_returns(ticker):
    # Q2a: price on top, daily log return below, sharing one date axis.
    close = load(ticker)
    r = log_returns(ticker)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    ax1.plot(close.index, close)
    ax1.set_ylabel("Price")
    ax1.set_title(f"{ticker}: closing price and daily log return")
    ax2.plot(r.index, r, linewidth=0.5)
    ax2.set_ylabel("Log return")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"q2a_{ticker}.png", dpi=120)
    plt.close(fig)

def plot_histogram(ticker):
    # Q2b: return density vs. the Gaussian with the same mean and std; count 4-std days.
    r = log_returns(ticker)
    mu, sigma = r.mean(), r.std()
    x = np.linspace(r.min(), r.max(), 500)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.hist(r, bins=200, density=True, alpha=0.6, label="Log returns")
        ax.plot(x, norm.pdf(x, mu, sigma), "r", label="Gaussian, same mean and std")
        ax.set_xlabel("Daily log return")
    ax1.set_ylabel("Density")
    ax1.set_title(f"{ticker}: linear scale")
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=0.1)
    ax2.set_title(f"{ticker}: log scale (shows the tails)")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"q2b_{ticker}.png", dpi=120)
    plt.close(fig)
    n_extreme = (abs(r - mu) > 4 * sigma).sum()
    n_gauss = len(r) * 2 * norm.sf(4)
    print(f"{ticker}: {n_extreme} days beyond 4 std, Gaussian expects {n_gauss:.2f}")


def plot_autocorr(ticker):
    # Q2c-d: autocorrelation of r and r^2 for lags 1-20, with the no-memory band.
    r = log_returns(ticker)
    band = 1.96 / np.sqrt(len(r))
    lags = np.arange(1, 21)
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(12, 4))
    for ax, x, name in ((ax1, r, "r"), (ax2, r ** 2, "r squared")):
        rho = autocorr(x)
        ax.bar(lags, rho)
        ax.axhline(band, color="r", linestyle="--")
        ax.axhline(-band, color="r", linestyle="--")
        ax.set_title(f"{ticker}: autocorrelation of {name}")
        ax.set_xlabel("Lag k (days)")
        print(f"{ticker} {name}: {np.sum(np.abs(rho) > band)} of 20 lags outside the band")
    ax1.set_ylabel("Sample autocorrelation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"q2d_{ticker}.png", dpi=120)
    plt.close(fig)


N = 20  # SMA window: the reference for the matched cutoffs


def plot_frequency_responses():
    # Q3d: magnitude responses of the three matched filters, in dB, on one figure.
    w_c = sma_cutoff(N)
    alpha = ema_alpha(w_c)
    filters = {
        "SMA (FIR)": (np.ones(N) / N, [1]),
        "EMA (1st-order IIR)": ([alpha], [1, -(1 - alpha)]),
        "Butterworth (2nd-order IIR)": butter(2, butter_wn(w_c)),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (b, a) in filters.items():
        w, h = freqz(b, a, worN=4096)
        ax.plot(w[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12), label=name)
    ax.axhline(-3, color="k", linestyle="--", label="-3 dB")
    ax.axvline(w_c, color="k", linestyle=":", label=f"cutoff = {w_c:.4f} rad/day")
    ax.set_xscale("log")
    ax.set_ylim(-60, 5)
    ax.set_xlabel("Frequency (rad/day, log scale)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(f"Frequency responses, matched to the {N}-day SMA cutoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q3d_frequency_responses.png", dpi=120)
    plt.close(fig)
    print(f"cutoff {w_c:.4f} rad/day (period {2 * np.pi / w_c:.1f} days), "
          f"EMA alpha {alpha:.4f}, Butterworth Wn {butter_wn(w_c):.4f}")


def plot_volatility_estimates(ticker="SPY", year="2020"):
        # Q3d: the three volatility estimates (sqrt of filtered r^2) over one year.
        # Filter the full history first, so every filter is warmed up when the year starts.
        r = log_returns(ticker)
        x = r ** 2
        w_c = sma_cutoff(N)
        estimates = {
            "SMA": sma(x, N),
            "EMA": ema(x, ema_alpha(w_c)),
            "Butterworth": clip_variance(butterworth(x, butter_wn(w_c)))[0],
        }
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(r.loc[year].index, r.loc[year].abs(), color="lightgray", width=1.0,
               label="|daily return|")
        for name, y in estimates.items():
            sigma = np.sqrt(y).loc[year]
            ax.plot(sigma.index, sigma, label=name)
            print(f"{name}: peak {sigma.max():.4f} on {sigma.idxmax().date()}")
        ax.set_ylabel("Daily volatility")
        ax.set_title(f"{ticker} {year}: volatility estimates from the three matched filters")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"q3d_volatility_{ticker}.png", dpi=120)
        plt.close(fig)


def count_negative_variance():
    # Q3e: how often the matched Butterworth outputs a variance below a tiny positive floor.
    Wn = butter_wn(sma_cutoff(N))
    for ticker in TICKERS:
        y = butterworth(log_returns(ticker) ** 2, Wn)
        _, n_clipped = clip_variance(y)
        print(f"{ticker}: Butterworth clipped on {n_clipped} of {len(y)} days, "
              f"lowest value {y.min():.2e}")


def forecast_spy_ema():
    # Q4: walk-forward forecast of next week's variance from the matched EMA on SPY,
    # scored against the historical-variance baseline, plus the forecast plot.
    r = log_returns("SPY")
    y = ema(r ** 2, ema_alpha(sma_cutoff(N)))
    rv = realized_variance(r)
    baseline = historical_variance(r)
    forecast, _ = walk_forward(y, rv)
    print(f"SPY, EMA: out-of-sample R^2 = {r2_oos(rv, forecast, baseline):.3f}")

    oos = forecast.notna()  # only the days that got an out-of-sample forecast
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(np.sqrt(rv[oos]), color="lightgray", linewidth=0.8, label="Realized (next 5 days)")
    ax.plot(np.sqrt(forecast[oos]), linewidth=0.9, label="EMA forecast")
    ax.plot(np.sqrt(baseline[oos]), "k--", linewidth=1, label="Baseline (historical)")
    ax.set_ylabel("Daily volatility")
    ax.set_title("SPY: walk-forward forecast vs realized volatility")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q4_forecast_SPY.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    for ticker in TICKERS:
        plot_price_and_returns(ticker)
        plot_histogram(ticker)
        plot_autocorr(ticker)
    plot_frequency_responses()
    plot_volatility_estimates()
    count_negative_variance()
    forecast_spy_ema()
