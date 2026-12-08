"""Synthetic yield-curve panel and optional FRED constant-maturity data loader."""
from __future__ import annotations
import argparse
from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
import requests


def generate_synthetic_yields(days: int = 1500, seed: int = 42,
                              start: str = "2018-01-01") -> pd.DataFrame:
    """Generate persistent level/slope/curvature factors and four decimal yield tenors."""
    if days < 100:
        raise ValueError("days must be at least 100")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    factors = np.zeros((len(dates), 3))
    factors[0] = [0.035, -0.006, 0.002]
    phi = np.array([0.995, 0.985, 0.96])
    vol = np.array([0.00035, 0.00030, 0.00022])
    for i in range(1, len(dates)):
        factors[i] = phi * factors[i - 1] + (1 - phi) * np.array([0.035, -0.006, 0.002]) + rng.normal(0, vol)
    loading = {
        "2Y": np.array([1.0, 0.80, 0.10]),
        "5Y": np.array([1.0, 0.45, 0.35]),
        "10Y": np.array([1.0, 0.10, 0.20]),
        "20Y": np.array([1.0, -0.05, 0.05]),
    }
    frame = pd.DataFrame({tenor: factors @ weights + rng.normal(0, 0.00008, len(dates))
                          for tenor, weights in loading.items()}, index=dates)
    frame.index.name = "date"
    return frame.clip(lower=0.001, upper=0.15)


def fetch_fred_yields(start: str = "2010-01-01", end: str | None = None,
                      timeout: int = 30) -> pd.DataFrame:
    """Download public FRED CSV series. No API key is required for fredgraph CSV."""
    series = {"2Y": "DGS2", "5Y": "DGS5", "10Y": "DGS10", "20Y": "DGS20"}
    frames = []
    for tenor, series_id in series.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        raw = pd.read_csv(StringIO(response.text))
        date_col, value_col = raw.columns[0], raw.columns[1]
        raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
        raw[value_col] = pd.to_numeric(raw[value_col], errors="coerce")
        raw = raw.dropna(subset=[date_col, value_col]).set_index(date_col)
        raw = raw.loc[pd.Timestamp(start):pd.Timestamp(end)] if end else raw.loc[pd.Timestamp(start):]
        frames.append(raw[value_col].rename(tenor) / 100.0)
    result = pd.concat(frames, axis=1).dropna().sort_index()
    result.index.name = "date"
    if result.empty:
        raise ValueError("FRED returned no overlapping observations for the requested range")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_yields.csv"))
    parser.add_argument("--days", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fred", action="store_true")
    parser.add_argument("--start", default="2010-01-01")
    args = parser.parse_args()
    frame = fetch_fred_yields(start=args.start) if args.fred else generate_synthetic_yields(args.days, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index_label="date")
    print(f"Saved {len(frame):,} rows to {args.output}")


if __name__ == "__main__":
    main()
