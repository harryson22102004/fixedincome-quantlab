"""Streamlit fixed-income quant research dashboard (synthetic by default)."""
import plotly.express as px
import streamlit as st
from fixedincome.data import generate_synthetic_yields, fetch_fred_yields
from fixedincome.curve import fit_nelson_siegel
from fixedincome.bonds import risk_measures
from fixedincome.returns import build_approximate_sleeve_returns
from fixedincome.signals import combine_signals
from fixedincome.backtest import run_backtest

st.set_page_config(page_title="FixedIncome QuantLab", layout="wide")
st.title("FixedIncome QuantLab")
st.caption("Research prototype. Synthetic yields are used by default; proxy returns are not bond index returns.")
with st.sidebar:
    source = st.radio("Data source", ["Synthetic", "FRED (network)"])
    days = st.slider("Synthetic observations", 500, 2500, 1500, 250)
    seed = st.number_input("Random seed", 0, 99999, 42)
    cost = st.slider("Trading cost (bps)", 0.0, 10.0, 2.0, 0.5)
    lookback = st.slider("Momentum lookback (days)", 21, 126, 63, 7)
yields = generate_synthetic_yields(days, int(seed)) if source == "Synthetic" else fetch_fred_yields()
latest = yields.iloc[-1]
fit = fit_nelson_siegel([2, 5, 10, 20], latest[["2Y", "5Y", "10Y", "20Y"]].values)
left, right = st.columns(2)
with left:
    st.subheader("Treasury constant-maturity yields")
    show = yields.reset_index().melt(id_vars="date", var_name="tenor", value_name="yield")
    st.plotly_chart(px.line(show, x="date", y="yield", color="tenor"), use_container_width=True)
with right:
    st.subheader("Latest Nelson–Siegel fit")
    st.metric("Curve fit RMSE (bp)", f"{fit['rmse'] * 10000:.2f}")
    st.write(dict(zip(["beta0", "beta1", "beta2", "tau"], fit["parameters"].round(5))))
returns = build_approximate_sleeve_returns(yields)
signals = combine_signals(yields, returns, lookback=lookback).dropna()
if len(signals) > 100:
    bt = run_backtest(returns.loc[signals.index], signals, transaction_cost_bps=cost)
    a,b,c,d = st.columns(4)
    a.metric("Strategy CAGR", f"{bt['summary']['cagr']:.2%}")
    b.metric("Annualized volatility", f"{bt['summary']['annualized_volatility']:.2%}")
    c.metric("Sharpe", f"{bt['summary']['sharpe']:.2f}")
    d.metric("Maximum drawdown", f"{bt['summary']['max_drawdown']:.2%}")
    chart = bt["daily"][["net_return", "benchmark_equal_weight"]].add(1).cumprod()
    st.plotly_chart(px.line(chart, title="Strategy vs equal-weight sleeve benchmark"), use_container_width=True)
    st.plotly_chart(px.area(bt["weights"], title="Signal-driven holdings"), use_container_width=True)
    st.download_button("Download daily backtest", bt["daily"].to_csv(), "fixedincome_backtest.csv", "text/csv")
else:
    st.warning("Not enough overlapping observations to evaluate the selected signal window.")
st.subheader("Bond risk calculator")
maturity = st.selectbox("Maturity (years)", [2, 5, 10, 20], index=2)
ytm = st.number_input("Yield to maturity (decimal)", min_value=0.0001, max_value=0.20, value=float(latest[f"{maturity}Y"]), format="%.5f")
coupon = st.number_input("Annual coupon rate (decimal)", min_value=0.0, max_value=0.20, value=float(latest[f"{maturity}Y"]), format="%.5f")
st.json(risk_measures(100.0, coupon, ytm, float(maturity)))
st.caption("Validate market conventions, costs and data quality before drawing conclusions.")
