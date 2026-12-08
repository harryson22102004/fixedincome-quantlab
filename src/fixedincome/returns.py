"""Build transparent approximate constant-maturity bond-sleeve returns."""
from __future__ import annotations
import pandas as pd
from .bonds import approximate_total_return

DURATION = {"2Y": 1.9, "5Y": 4.5, "10Y": 8.2, "20Y": 13.4}
CONVEXITY = {"2Y": 4.5, "5Y": 25.0, "10Y": 78.0, "20Y": 210.0}
MATURITY = {"2Y": 2.0, "5Y": 5.0, "10Y": 10.0, "20Y": 20.0}


def build_approximate_sleeve_returns(yields: pd.DataFrame) -> pd.DataFrame:
    """Approximate daily returns from carry, local roll-down and yield repricing."""
    missing = set(DURATION) - set(yields.columns)
    if missing:
        raise ValueError(f"missing yield tenors: {sorted(missing)}")
    delta = yields.diff()
    result = pd.DataFrame(index=yields.index)
    for tenor in DURATION:
        adjacent = {"2Y": "5Y", "5Y": "10Y", "10Y": "20Y", "20Y": "10Y"}[tenor]
        slope_per_year = (yields[adjacent] - yields[tenor]) / (MATURITY[adjacent] - MATURITY[tenor])
        roll_dy = -slope_per_year / 252.0
        roll_return = -DURATION[tenor] * roll_dy
        result[tenor] = [
            approximate_total_return(float(carry), DURATION[tenor], CONVEXITY[tenor],
                                    float(change) if pd.notna(change) else 0.0,
                                    float(roll) if pd.notna(roll) else 0.0)
            for carry, change, roll in zip(yields[tenor].shift(1), delta[tenor], roll_return)
        ]
    return result.dropna()
