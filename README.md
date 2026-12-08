# FixedIncome QuantLab

A reproducible Python research platform for fixed-income total-return analysis, yield-curve modelling, bond risk, signal research, portfolio construction and walk-forward backtesting.

> **Research / data scope:** The default dataset is synthetic. Optional FRED Treasury yields are public macro-market observations, not bond total-return index data. The project approximates constant-maturity duration sleeves using carry and yield-change repricing; it does not claim to reproduce investable bond-index returns or State Street investment strategies. Educational research only, not investment advice.

## Workflow
1. Ingest Treasury constant-maturity yields from local synthetic data or FRED CSV.
2. Fit Nelson–Siegel and Nelson–Siegel–Svensson curves.
3. Price fixed-coupon bonds and calculate YTM, modified duration, convexity and DV01.
4. Create curve, momentum and carry-oriented signals.
5. Convert yield changes into approximate total-return sleeves.
6. Construct long-only inverse-volatility portfolios with weight and duration controls.
7. Backtest with one-period signal lag, transaction costs and performance attribution.
8. Inspect results in a Streamlit dashboard.

## Quick start
Python 3.10+:

    git clone https://github.com/harryson22102004/fixedincome-quantlab
    cd fixedincome-quantlab
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    streamlit run app.py

Run tests: `pytest -q`

Generate offline data:
    python -m fixedincome.data --output data/synthetic_yields.csv --days 1500 --seed 42

Download public FRED yields (network required):
    python -m fixedincome.data --fred --output data/fred_yields.csv --start 2010-01-01

## Conventions and limitations
- Yield levels are decimal annual yields (0.04 means 4%); maturities are years.
- Bond coupon and yield are annual nominal rates with configurable coupon frequency.
- Modified duration, convexity and DV01 use symmetric finite differences.
- FRED DGS series are constant-maturity par yields, not zero-coupon spot curves.
- The return sleeves are stylised duration proxies, not actual securities or historical bond-index total returns.
- Carry, roll-down and yield repricing are approximations; no accrued-interest settlement, financing, coupon reinvestment, taxes, liquidity or security selection is modelled.
- Backtests are sensitive to assumptions, costs and parameter selection. Out-of-sample results do not establish future performance.

## Structure
    src/fixedincome/{data,curve,bonds,returns,signals,portfolio,backtest}.py
    app.py
    sql/schema.sql
    docs/methodology.md
    tests/

## Research extensions
Add bond-level cash-flow schedules, clean/dirty prices, OIS/zero curves, futures CTD conversion, key-rate hedging, multi-currency curves, liquidity-aware execution and independent benchmark validation.
