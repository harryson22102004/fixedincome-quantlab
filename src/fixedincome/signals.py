"""Lag-aware curve and return signals for research experiments."""
from __future__ import annotations
import pandas as pd


def curve_features(yields: pd.DataFrame) -> pd.DataFrame:
    required = {"2Y", "5Y", "10Y", "20Y"}
    if not required.issubset(yields.columns):
        raise ValueError(f"yield panel must contain {sorted(required)}")
    out = pd.DataFrame(index=yields.index)
    out["slope_10y_2y"] = yields["10Y"] - yields["2Y"]
    out["slope_20y_5y"] = yields["20Y"] - yields["5Y"]
    out["curvature_2_5_10"] = 2 * yields["5Y"] - yields["2Y"] - yields["10Y"]
    for tenor in ["2Y", "5Y", "10Y", "20Y"]:
        out[f"change_21d_{tenor}"] = yields[tenor].diff(21)
    return out


def momentum_signals(sleeve_returns: pd.DataFrame, lookback: int = 63,
                     vol_window: int = 21) -> pd.DataFrame:
    if lookback < 2 or vol_window < 2:
        raise ValueError("lookback and vol_window must be at least 2")
    momentum = (1 + sleeve_returns).rolling(lookback).apply(lambda x: x.prod() - 1, raw=True)
    volatility = sleeve_returns.rolling(vol_window).std() * (252 ** 0.5)
    return momentum / volatility.replace(0, float("nan"))


def combine_signals(yields: pd.DataFrame, sleeve_returns: pd.DataFrame,
                    lookback: int = 63) -> pd.DataFrame:
    momentum = momentum_signals(sleeve_returns, lookback=lookback)
    carry = yields.reindex(sleeve_returns.index)
    score = momentum.copy()
    for tenor in score.columns:
        rolling_mean = carry[tenor].rolling(252, min_periods=60).mean()
        rolling_std = carry[tenor].rolling(252, min_periods=60).std().replace(0, float("nan"))
        score[tenor] = score[tenor] + 0.15 * (carry[tenor] - rolling_mean) / rolling_std
    return score.replace([float("inf"), -float("inf")], float("nan"))
