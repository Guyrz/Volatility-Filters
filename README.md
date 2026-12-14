# Volatility Filters

**Can classic signal-processing filters forecast how much a market will move next week?**

This project treats daily volatility estimation as a filtering problem. It builds three causal low-pass filters (SMA, EMA, Butterworth), matches their cutoffs so they smooth equally, and tests whether a filter's output can forecast next week's realized variance better than the long-run average, using only data available at each point in time.

Status: in progress. Questions 1 to 4 of the plan are done (data, return statistics, filters, walk-forward forecast).

## Result so far

Forecasting next week's S&P 500 (SPY) volatility from an EMA of recent squared returns, refitted monthly on past data only, cut the squared forecast error by **31%** compared with the long-run average (out-of-sample R² = **0.305**, 2013 to 2026).

That number leans heavily on the 2020 crash: 75% of the forecast's squared error falls in 2020, and excluding 2020 the out-of-sample R² is **0.15**. The filter still beats the baseline outside the crisis, by less.

![SPY walk-forward forecast](figures/q4_forecast_SPY.png)

## Method

**1. Data.** Daily adjusted closing prices for SPY (US stocks), TLT (long-term US Treasury bonds) and EURUSD=X (euro / dollar), 2010-01-01 to 2026-11-30, from Yahoo Finance. Cached as CSV in `data/` so every result is reproducible offline.

**2. Returns: direction vs size.** Daily log returns r_t = ln(P_t / P_{t-1}). Prices are a random walk (non-stationary), so all statistics use returns.
- Returns are heavy-tailed: SPY has 32 days beyond 4 standard deviations, where a Gaussian expects 0.27.
- Daily returns have almost no usable memory: SPY's largest direction autocorrelation is -0.10 (about 1% of variance), its sign flips from lag to lag, and it mostly comes from the 2020 crash.
- Squared returns have strong, persistent memory: on all three assets all 20 lags are positive and outside the band, starting near 0.4 for SPY and decaying slowly. So the *size* of tomorrow's move is predictable from recent moves (volatility clustering). This is what the filters exploit.

**3. Three causal filters on r².** The input is r_t² (a noisy one-day measurement of variance); the output is an estimate of today's variance, and its square root is the volatility.

| Filter | Type | Parameter |
|---|---|---|
| SMA, 20 days | FIR | N = 20 (fixed reference, not tuned) |
| EMA | 1st-order IIR | alpha = 0.1298 |
| Butterworth | 2nd-order IIR | Wn = 0.0443 (fraction of Nyquist) |

- **Causal only.** Every output uses day t and earlier. The Butterworth runs forward with `lfilter`; `filtfilt` (forward-backward, zero phase) is never used because it reads future data. A test checks causality for all three filters.
- **Matched cutoffs.** All three keep 71% of a wave's amplitude (-3 dB) at the same frequency, 0.1393 rad/day (a 45-day cycle), set by the 20-day SMA. The SMA cutoff is found numerically (`brentq`), the EMA's alpha in closed form, the Butterworth's Wn by a unit change. With equal smoothing, the remaining differences come from the filters' shape.

![Frequency responses](figures/q3d_frequency_responses.png)

On SPY in 2020 the trade-off is visible: the EMA reacts fastest (peak 6.8% daily vol on 16 March), while the SMA and Butterworth peak lower and 11 days later.

![Volatility estimates, SPY 2020](figures/q3d_volatility_SPY.png)

The Butterworth's complex poles make it overshoot after sudden drops, so unlike the SMA and EMA its output is not guaranteed to stay positive. On this data it never went negative (0 clipped days on all three assets), but that is a property of the data, not the filter, so the output is clipped at a tiny positive floor as a safeguard.

**4. Walk-forward forecast.**
- **Target:** realized variance over the next 5 trading days, RV_t = mean of r² over days t+1..t+5. It is the answer key only, never an input.
- **Forecast:** a least-squares line RV ≈ b0 + b1·y_t, where y_t is the filter output.
- **Walk-forward:** start after 3 years (756 days); refit every 21 trading days (about monthly) on days 0..t0-5 only, since a day's target is complete only 5 days later; forecast the next 21 days; repeat. A test checks that no training target overlaps a forecast day.
- **Baseline:** historical variance, the average of r² over all days up to t.
- **Score:** out-of-sample R² = 1 - SSE(forecast) / SSE(baseline). Positive means the filter beats the baseline.

## Limitations

- So far only one filter (EMA) on one asset (SPY) is scored. The result is a single number with no confidence interval yet.
- Squared error is dominated by crises: most of the score comes from 2020.
- The ±1.96/√N autocorrelation band assumes independent returns. Under volatility clustering it is too narrow, so "outside the band" overstates the memory in return direction.
- The forecast lags sudden shocks: in March 2020 it underestimated realized volatility, and in calm periods it sits slightly above it.
- Daily closing prices only; no intraday data.

## Repository

```
data/        cached daily prices (SPY, TLT, EURUSD=X)
src/
  data.py      download, clean, cache, load; log returns
  filters.py   SMA, EMA, Butterworth; cutoff matching; variance clip
  forecast.py  realized variance target, least-squares line, baseline, walk-forward loop
  evaluate.py  autocorrelation, out-of-sample R²
tests/       EMA vs pandas, causality, no look-ahead in walk-forward
main.py      regenerates every figure and printed number
figures/     output plots
```

## How to run

Python 3.12. On Windows:

```powershell
py -m pip install numpy pandas scipy matplotlib yfinance pytest
py main.py          # rebuilds figures/ and prints the results
py -m pytest        # runs the tests
```

`py -m src.data` re-downloads the prices; it is not needed, since the CSVs are committed.
