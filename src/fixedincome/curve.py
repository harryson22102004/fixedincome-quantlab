"""Parametric yield-curve models and least-squares fitting."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def nelson_siegel(maturity, beta0: float, beta1: float, beta2: float, tau: float):
    t = np.asarray(maturity, dtype=float)
    if tau <= 0:
        raise ValueError("tau must be positive")
    x = np.maximum(t, 1e-8) / tau
    loading1 = (1 - np.exp(-x)) / x
    loading2 = loading1 - np.exp(-x)
    return beta0 + beta1 * loading1 + beta2 * loading2


def nelson_siegel_svensson(maturity, beta0: float, beta1: float, beta2: float,
                           beta3: float, tau1: float, tau2: float):
    t = np.asarray(maturity, dtype=float)
    if tau1 <= 0 or tau2 <= 0:
        raise ValueError("taus must be positive")
    x1, x2 = np.maximum(t, 1e-8) / tau1, np.maximum(t, 1e-8) / tau2
    l1 = (1 - np.exp(-x1)) / x1
    l2 = l1 - np.exp(-x1)
    l3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return beta0 + beta1 * l1 + beta2 * l2 + beta3 * l3


def fit_nelson_siegel(maturities, yields) -> dict:
    t, y = np.asarray(maturities, dtype=float), np.asarray(yields, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y) & (t > 0)
    t, y = t[mask], y[mask]
    if len(t) < 4:
        raise ValueError("at least four valid tenor observations are required")
    x0 = np.array([float(np.median(y)), float(y[0] - y[-1]), 0.0, 2.0])
    fit = least_squares(lambda p: nelson_siegel(t, *p) - y, x0,
                        bounds=([-0.10, -0.20, -0.20, 0.05], [0.30, 0.20, 0.20, 30.0]))
    fitted = nelson_siegel(t, *fit.x)
    return {"parameters": fit.x, "maturities": t, "observed": y,
            "fitted": fitted, "rmse": float(np.sqrt(np.mean((fitted - y) ** 2))),
            "success": bool(fit.success)}


def fit_nss(maturities, yields) -> dict:
    t, y = np.asarray(maturities, dtype=float), np.asarray(yields, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y) & (t > 0)
    t, y = t[mask], y[mask]
    if len(t) < 7:
        raise ValueError("at least seven tenor observations are recommended for NSS")
    x0 = np.array([float(np.median(y)), float(y[0] - y[-1]), 0.0, 0.0, 1.5, 5.0])
    fit = least_squares(lambda p: nelson_siegel_svensson(t, *p) - y, x0,
                        bounds=([-0.10, -0.20, -0.20, -0.20, 0.05, 0.05],
                                [0.30, 0.20, 0.20, 0.20, 30.0, 40.0]), max_nfev=5000)
    fitted = nelson_siegel_svensson(t, *fit.x)
    return {"parameters": fit.x, "maturities": t, "observed": y,
            "fitted": fitted, "rmse": float(np.sqrt(np.mean((fitted - y) ** 2))),
            "success": bool(fit.success)}


def fit_curve_panel(yields: pd.DataFrame, tenor_years: dict[str, float] | None = None) -> pd.DataFrame:
    tenor_years = tenor_years or {"2Y": 2.0, "5Y": 5.0, "10Y": 10.0, "20Y": 20.0}
    rows = []
    for date, row in yields.iterrows():
        available = [(tenor_years[c], row[c]) for c in yields.columns if c in tenor_years and pd.notna(row[c])]
        if len(available) < 4:
            continue
        maturities, rates = zip(*available)
        fit = fit_nelson_siegel(maturities, rates)
        b0, b1, b2, tau = fit["parameters"]
        rows.append({"date": date, "beta0": b0, "beta1": b1, "beta2": b2,
                     "tau": tau, "fit_rmse": fit["rmse"]})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()
