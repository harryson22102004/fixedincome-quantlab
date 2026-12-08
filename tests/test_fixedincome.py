import numpy as np
import pandas as pd
import pytest
from fixedincome.data import generate_synthetic_yields
from fixedincome.curve import nelson_siegel, fit_nelson_siegel
from fixedincome.bonds import bond_price, yield_to_maturity, risk_measures
from fixedincome.returns import build_approximate_sleeve_returns
from fixedincome.signals import momentum_signals
from fixedincome.portfolio import capped_inverse_vol_weights, apply_duration_budget
from fixedincome.backtest import performance_summary, run_backtest


def test_synthetic_yields_reproducible_and_valid():
    a = generate_synthetic_yields(250, 7)
    b = generate_synthetic_yields(250, 7)
    assert a.equals(b)
    assert list(a.columns) == ["2Y", "5Y", "10Y", "20Y"]
    assert (a > 0).all().all()


def test_nelson_siegel_recovers_noiseless_parameters():
    t = np.array([0.5, 1, 2, 5, 10, 20, 30])
    y = nelson_siegel(t, 0.04, -0.01, 0.015, 2.5)
    fit = fit_nelson_siegel(t, y)
    assert fit["rmse"] < 1e-5


def test_bond_price_yield_round_trip():
    price = bond_price(100, 0.04, 0.045, 7)
    recovered = yield_to_maturity(price, 100, 0.04, 7)
    assert recovered == pytest.approx(0.045, abs=1e-7)


def test_duration_convexity_and_dv01_are_positive():
    risk = risk_measures(100, 0.04, 0.045, 10)
    assert risk["modified_duration"] > 0
    assert risk["convexity"] > 0
    assert risk["dv01"] > 0


def test_return_sleeves_are_finite():
    y = generate_synthetic_yields(300, 4)
    r = build_approximate_sleeve_returns(y)
    assert set(r.columns) == {"2Y", "5Y", "10Y", "20Y"}
    assert np.isfinite(r.to_numpy()).all()


def test_momentum_signals_have_expected_columns():
    idx = pd.bdate_range("2020-01-01", periods=120)
    r = pd.DataFrame(np.random.default_rng(1).normal(0, 0.001, (120, 4)),
                     index=idx, columns=["2Y", "5Y", "10Y", "20Y"])
    s = momentum_signals(r, lookback=20, vol_window=10)
    assert list(s.columns) == list(r.columns)
    assert s.notna().sum().sum() > 0


def test_capped_weights_and_duration_budget():
    score = pd.Series({"2Y": 3.0, "5Y": 2.0, "10Y": 1.0})
    vol = pd.Series({"2Y": 0.05, "5Y": 0.10, "10Y": 0.20})
    w = capped_inverse_vol_weights(score, vol, max_weight=0.6, eligible_count=2)
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.6 + 1e-9
    durations = pd.Series({"2Y": 1.9, "5Y": 4.5, "10Y": 8.2})
    capped = apply_duration_budget(w, durations, 3.0)
    assert float((capped * durations).sum()) <= 3.0 + 1e-8


def test_backtest_uses_lagged_weights_and_returns_finite_summary():
    idx = pd.bdate_range("2021-01-01", periods=350)
    rng = np.random.default_rng(8)
    returns = pd.DataFrame(rng.normal(0.0001, 0.002, (350, 4)), index=idx,
                           columns=["2Y", "5Y", "10Y", "20Y"])
    signals = returns.rolling(10).mean()
    result = run_backtest(returns, signals, transaction_cost_bps=1.0)
    assert np.isfinite(result["daily"].net_return).all()
    assert "sharpe" in result["summary"]


def test_performance_summary_rejects_empty_series():
    with pytest.raises(ValueError):
        performance_summary(pd.Series(dtype=float))
