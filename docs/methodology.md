# Methodology and research controls

## Data
The synthetic generator simulates persistent level, slope and curvature factors. Optional FRED inputs are public DGS2, DGS5, DGS10 and DGS20 daily constant-maturity Treasury par-yield series. Raw FRED yields are in percent and converted to decimal rates. Missing dates are intersected across series.

## Yield curves
Nelson–Siegel uses beta0 (long-run level), beta1 (short-end slope), beta2 (curvature) and tau (decay). NSS adds another curvature loading and decay parameter. The default panel has four tenors, so NSS fitting is exposed as a general function but should not be fitted to this four-tenor panel without additional maturity observations.

## Bond analytics
Coupon cash flows are discounted using annual nominal YTM compounded at coupon frequency. Modified duration, convexity and DV01 are computed using symmetric finite differences. The calculator assumes regular periods and does not model accrued interest, irregular coupon dates or day-count conventions.

## Approximate return sleeves
The four sleeves represent 2-, 5-, 10- and 20-year constant-maturity duration exposures. Daily return approximation is:
    carry / 252 - duration * delta_yield + 0.5 * convexity * delta_yield^2 + roll_down
This is a stylised approximation, not a realised security or benchmark total-return series.

## Signals and execution timing
Momentum is a trailing cumulative return divided by trailing annualised volatility. A relative carry component compares current yield with its trailing one-year mean. Signals are observed at time t; the backtest uses weights shifted by one row, so the signal cannot earn the same day's return. Costs are proportional to one-way absolute weight turnover.

## Portfolio controls
The sample allocator selects the highest positive scores, uses inverse realised volatility, caps individual weights and scales exposure to respect a maximum duration budget. Scaling leaves the residual as cash. The allocator is long-only and deliberately simple.

## Performance and validation
The summary reports CAGR, annualised volatility, Sharpe ratio, maximum drawdown and total return. A chronological split helper separates training and test periods. Robust research should add nested walk-forward parameter selection, benchmarked transaction costs, liquidity constraints, stress periods, uncertainty intervals and independent replication.

## Research integrity
Check timestamp alignment, survivorship, look-ahead, parameter overfit, transaction costs, macro announcement timing and curve-construction assumptions before drawing investment conclusions.
