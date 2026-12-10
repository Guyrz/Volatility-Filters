"""Download, clean, cache and load daily closing prices."""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "TLT", "EURUSD=X"]
START = "2010-01-01"
END = "2026-12-01"  # yfinance excludes the end date, so the last day kept is 2026-11-30
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def csv_path(ticker):
    return DATA_DIR / f"{ticker}.csv"


def download(ticker):
    hist = yf.Ticker(ticker).history(start=START, end=END, auto_adjust=True)
    close = hist["Close"]
    close.index = close.index.tz_localize(None).normalize()
    close.index.name = "Date"
    close.name = "Close"
    return close


def clean(close):
    n_start = len(close)
    close = close.dropna()
    n_missing = n_start - len(close)
    dup = close.index.duplicated(keep="first")
    close = close[~dup]
    bad = close <= 0
    close = close[~bad]
    close = close.sort_index()
    print(f"  dropped: {n_missing} missing, {dup.sum()} duplicate dates, {bad.sum()} prices <= 0")
    return close


def download_all():
    DATA_DIR.mkdir(exist_ok=True)
    for ticker in TICKERS:
        print(ticker)
        close = clean(download(ticker))
        close.to_csv(csv_path(ticker))
        print(f"  saved {len(close)} rows, {close.index[0].date()} to {close.index[-1].date()}")


def load(ticker):
    return pd.read_csv(csv_path(ticker), index_col="Date", parse_dates=True)["Close"]

def log_returns(ticker):
    # r_t = ln(P_t / P_{t-1}): daily log return from cached closing prices.
    # The first day has no previous price, so it is NaN and gets dropped.
    close = load(ticker)
    r = np.log(close / close.shift(1)).dropna()
    r.name = "LogReturn"
    return r

if __name__ == "__main__":
    download_all()