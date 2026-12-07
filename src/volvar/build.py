"""Build results tables and charts from raw prices."""

from pathlib import Path

import pandas as pd

from volvar.charts import volatility_chart
from volvar.data import TICKERS, load_prices
from volvar.fetch import write_checksums
from volvar.realized import log_returns, realized_variance


def clustering_table(returns: dict[str, pd.Series], lags: tuple[int, ...] = (1, 5, 21)) -> pd.DataFrame:
    rows = [
        {
            "ticker": ticker,
            "lag": lag,
            "acf_returns": r.autocorr(lag),
            "acf_squared_returns": (r**2).autocorr(lag),
        }
        for ticker, r in returns.items()
        for lag in lags
    ]
    return pd.DataFrame(rows, columns=["ticker", "lag", "acf_returns", "acf_squared_returns"])


def build_all(raw: Path, results: Path, charts: Path) -> list[Path]:
    results.mkdir(parents=True, exist_ok=True)
    prices = {t: load_prices(raw, t) for t in TICKERS}
    first = prices[TICKERS[0]].index
    for t, p in prices.items():
        if not p.index.equals(first):
            bad = first.symmetric_difference(p.index).min().date()
            raise ValueError(f"{t} dates differ from {TICKERS[0]}; first differing date {bad}")
    rv = pd.DataFrame({t: realized_variance(p) for t, p in prices.items()}).dropna()  # common dates
    rv_path = results / "realized_variance.csv"
    rv.to_csv(rv_path)

    clustering_path = results / "volatility_clustering.csv"
    returns = {t: log_returns(p["close"]) for t, p in prices.items()}
    clustering_table(returns).to_csv(clustering_path, index=False)

    checksums_path = write_checksums(raw, results)
    retrieved = (raw / "RETRIEVED.txt").read_text().strip()
    return [rv_path, clustering_path, checksums_path, *volatility_chart(rv, retrieved, charts)]
