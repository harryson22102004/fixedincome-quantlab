"""Walk-forward portfolio simulation with lagged signals and trading costs."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .portfolio import build_weight_matrix


def performance_summary(returns: pd.Series, periods_per_year: int = 252) -> dict:
    values = returns.dropna().astype(float)
    if values.empty:
        raise ValueError("returns cannot be empty")
    wealth = (1 + values).cumprod()
    years = len(values) / periods_per_year
    cagr = float(wealth.iloc[-1] ** (1 / years) - 1) if years > 0 and wealth.iloc[-1] > 0 else float("nan")
    vol = float(values.std(ddof=1) * np.sqrt(periods_per_year)) if len(values) > 1 else 0.0
    sharpe = float(values.mean() / values.std(ddof=1) * np.sqrt(periods_per_year)) if len(values) > 1 and values.std(ddof=1) > 0 else float("nan")
    drawdown = wealth / wealth.cummax() - 1
    return {"observations": int(len(values)), "cagr": cagr, "annualized_volatility": vol,
            "sharpe": sharpe, "max_drawdown": float(drawdown.min()),
            "total_return": float(wealth.iloc[-1] - 1)}


def run_backtest(sleeve_returns: pd.DataFrame, signals: pd.DataFrame,
                 transaction_cost_bps: float = 2.0,
                 max_weight: float = 0.50, eligible_count: int = 2,
                 max_duration: float = 8.0) -> dict:
    if transaction_cost_bps < 0:
        raise ValueError("transaction costs cannot be negative")
    common = sleeve_returns.index.intersection(signals.index)
    returns = sleeve_returns.loc[common].astype(float)
    scores = signals.loc[common].reindex(columns=returns.columns)
    weights = build_weight_matrix(scores, returns, max_weight, eligible_count, max_duration)
    traded_weights = weights.shift(1).fillna(0.0)
    gross = (traded_weights * returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1).fillna(weights.iloc[0].abs().sum())
    costs = turnover * transaction_cost_bps * 1e-4
    net = gross - costs
    benchmark = returns.mean(axis=1)
    output = pd.DataFrame({"gross_return": gross, "transaction_cost": costs,
                           "net_return": net, "benchmark_equal_weight": benchmark,
                           "turnover": turnover})
    return {"daily": output, "weights": weights, "summary": performance_summary(net),
            "benchmark_summary": performance_summary(benchmark),
            "total_turnover": float(turnover.sum())}


def split_backtest(sleeve_returns: pd.DataFrame, signals: pd.DataFrame,
                   split_date: str, **kwargs) -> dict:
    split = pd.Timestamp(split_date)
    result = run_backtest(sleeve_returns, signals, **kwargs)
    daily = result["daily"]
    train = daily.loc[daily.index < split, "net_return"]
    test = daily.loc[daily.index >= split, "net_return"]
    return {"train": performance_summary(train), "test": performance_summary(test),
            "daily": daily, "weights": result["weights"]}
