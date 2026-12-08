"""Build results tables and charts from raw prices."""

from pathlib import Path

import pandas as pd

from volvar.charts import forecast_chart, qlike_chart, volatility_chart
from volvar.data import TICKERS, load_prices
from volvar.evaluate import dm_table, loss_table, qlike_shifted
from volvar.fetch import write_checksums
from volvar.forecast import EWMA, Rolling, walk_forward
from volvar.garch import GARCH
from volvar.har import HAR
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

    parts, garch_params = [], []
    for t in TICKERS:
        for make in (Rolling, EWMA, GARCH, HAR):  # fresh model per ticker
            f, params = walk_forward(returns[t].loc[rv.index], rv[t], make())
            parts.append(f.rename("forecast").reset_index().assign(ticker=t, model=f.name))
            if f.name == "garch":
                garch_params.append(params.reset_index().assign(ticker=t))
    forecasts = pd.concat(parts)[["date", "ticker", "model", "forecast"]].reset_index(drop=True)
    forecasts_path = results / "forecasts.csv"
    forecasts.to_csv(forecasts_path, index=False)
    garch_path = results / "garch_params.csv"
    pd.concat(garch_params)[["date", "ticker", "omega", "alpha", "beta", "nu", "converged"]].to_csv(
        garch_path, index=False
    )
    losses_path = results / "forecast_losses.csv"
    losses = loss_table(rv, forecasts)
    losses.to_csv(losses_path, index=False)
    dm_path = results / "diebold_mariano.csv"
    dm = dm_table(rv, forecasts, ["rolling", "garch", "har"])  # the primary family: 12 tests
    dm.to_csv(dm_path, index=False)
    # robustness: squared returns as the target; they can be 0, so QLIKE is replaced by its shifted form
    sq = pd.DataFrame({t: returns[t].loc[rv.index] ** 2 for t in TICKERS})
    sq_path = results / "forecast_losses_sq_returns.csv"
    loss_table(sq, forecasts, qlike_shifted, "qlike_shifted").to_csv(sq_path, index=False)

    checksums_path = write_checksums(raw, results)
    retrieved = (raw / "RETRIEVED.txt").read_text().strip()
    return [
        rv_path,
        clustering_path,
        forecasts_path,
        garch_path,
        losses_path,
        dm_path,
        sq_path,
        checksums_path,
        *volatility_chart(rv, retrieved, charts),
        *forecast_chart(rv, forecasts, "ewma", retrieved, charts),
        *qlike_chart(losses, dm, retrieved, charts),
    ]
