"""Fixed-coupon bond pricing and first/second-order interest-rate risk."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq


def bond_price(face: float, coupon_rate: float, ytm: float, maturity: float,
               frequency: int = 2) -> float:
    if face <= 0 or maturity <= 0 or frequency <= 0 or ytm <= -frequency:
        raise ValueError("invalid face, maturity, frequency or yield")
    periods = max(1, int(round(maturity * frequency)))
    coupon = face * coupon_rate / frequency
    discount = 1 + ytm / frequency
    times = np.arange(1, periods + 1)
    cashflows = np.full(periods, coupon, dtype=float)
    cashflows[-1] += face
    return float(np.sum(cashflows / discount ** times))


def yield_to_maturity(price: float, face: float, coupon_rate: float,
                      maturity: float, frequency: int = 2) -> float:
    if price <= 0:
        raise ValueError("price must be positive")
    objective = lambda y: bond_price(face, coupon_rate, y, maturity, frequency) - price
    return float(brentq(objective, -0.95 * frequency, 2.0))


def risk_measures(face: float, coupon_rate: float, ytm: float, maturity: float,
                  frequency: int = 2, bump: float = 1e-4) -> dict:
    if bump <= 0:
        raise ValueError("bump must be positive")
    price = bond_price(face, coupon_rate, ytm, maturity, frequency)
    p_down = bond_price(face, coupon_rate, ytm - bump, maturity, frequency)
    p_up = bond_price(face, coupon_rate, ytm + bump, maturity, frequency)
    duration = (p_down - p_up) / (2 * price * bump)
    convexity = (p_down + p_up - 2 * price) / (price * bump ** 2)
    return {"price": price, "modified_duration": float(duration),
            "convexity": float(convexity), "dv01": float(duration * price * 1e-4),
            "price_down_1bp": p_down, "price_up_1bp": p_up}


def approximate_total_return(carry_yield: float, duration: float,
                             convexity: float, delta_yield: float,
                             roll_down_return: float = 0.0) -> float:
    return float(carry_yield / 252.0 + roll_down_return
                 - duration * delta_yield + 0.5 * convexity * delta_yield ** 2)
