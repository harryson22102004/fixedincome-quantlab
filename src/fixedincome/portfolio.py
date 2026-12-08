"""Long-only inverse-volatility allocation with weight and duration controls."""
from __future__ import annotations
import pandas as pd


def capped_inverse_vol_weights(scores: pd.Series, volatility: pd.Series,
                               max_weight: float = 0.50,
                               eligible_count: int = 2) -> pd.Series:
    if not 0 < max_weight <= 1 or eligible_count < 1:
        raise ValueError("max_weight must be in (0,1] and eligible_count positive")
    valid = scores.dropna().index.intersection(volatility.dropna().index)
    valid = [x for x in valid if scores[x] > 0 and volatility[x] > 0]
    weights = pd.Series(0.0, index=scores.index)
    if not valid:
        return weights
    selected = scores.loc[valid].nlargest(min(eligible_count, len(valid))).index
    raw = 1.0 / volatility.loc[selected].clip(lower=1e-8)
    raw = raw / raw.sum()
    result = pd.Series(0.0, index=selected)
    remaining, active = 1.0, list(selected)
    while active and remaining > 1e-10:
        base = (raw.loc[active] / raw.loc[active].sum()) * remaining
        over = base[base > max_weight + 1e-12]
        if over.empty:
            result.loc[active] = base
            remaining = 0.0
        else:
            for name in over.index:
                result.loc[name] = max_weight
                remaining -= max_weight
                active.remove(name)
    if remaining > 1e-8:
        return weights
    weights.loc[selected] = result
    return weights


def apply_duration_budget(weights: pd.Series, durations: pd.Series,
                          max_portfolio_duration: float = 8.0) -> pd.Series:
    if max_portfolio_duration <= 0:
        raise ValueError("max_portfolio_duration must be positive")
    aligned = durations.reindex(weights.index)
    exposure = float((weights * aligned).sum())
    if exposure <= max_portfolio_duration or exposure <= 0:
        return weights.copy()
    return weights * (max_portfolio_duration / exposure)


def build_weight_matrix(signals: pd.DataFrame, returns: pd.DataFrame,
                        max_weight: float = 0.50, eligible_count: int = 2,
                        max_duration: float = 8.0) -> pd.DataFrame:
    vols = returns.rolling(21, min_periods=10).std() * (252 ** 0.5)
    durations = pd.Series({"2Y": 1.9, "5Y": 4.5, "10Y": 8.2, "20Y": 13.4})
    rows = []
    for date, score in signals.iterrows():
        vol = vols.loc[date] if date in vols.index else pd.Series(dtype=float)
        weights = capped_inverse_vol_weights(score, vol, max_weight, eligible_count)
        weights = apply_duration_budget(weights, durations, max_duration)
        rows.append(weights.rename(date))
    return pd.DataFrame(rows).reindex(columns=returns.columns).fillna(0.0)
