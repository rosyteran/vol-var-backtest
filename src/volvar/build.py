"""Build results tables and charts from raw prices."""

from pathlib import Path

import pandas as pd

from volvar.charts import exceedance_chart, forecast_chart, qlike_chart, volatility_chart
from volvar.data import TICKERS, load_prices
from volvar.backtest import christoffersen, conditional_coverage, kupiec, traffic_light
from volvar.evaluate import SPLIT, dm_table, loss_table, qlike_shifted
from volvar.fetch import write_checksums
from volvar.forecast import EWMA, Rolling, walk_forward
from volvar.garch import GARCH
from volvar.har import HAR
from volvar.realized import log_returns, realized_variance
from volvar.var import historical_var, model_nu, var_series

LEVELS = (0.99, 0.95)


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


def var_tables(returns: pd.Series, rv: pd.Series, fits: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """VaR backtest rows, 99% traffic-light rows and the fitted nu at each refit, for one ticker.

    fits maps model name to (model, forecasts, params). A hit on day t is return_t < -VaR_t.
    """
    ticker = returns.name
    var, nus = {}, []  # var: (model, dist, level) -> VaR series
    for name, (model, f, params) in fits.items():
        nu = model_nu(returns, rv, model, params)
        nus.append(nu.rename_axis("date").reset_index().assign(ticker=ticker, model=name))
        for dist in ("normal", "t"):
            for level in LEVELS:
                var[name, dist, level] = var_series(f, level, dist, nu)
    for level in LEVELS:
        var["hs", "empirical", level] = historical_var(returns, level)
    index = next(iter(var.values())).index
    for key, v in var.items():
        if not v.index.equals(index):
            raise ValueError(f"{ticker} {key}: VaR dates differ from the other models")
    for key, v in var.items():
        if v.isna().any():
            raise ValueError(f"{ticker} {key}: VaR contains NaN")
    r = returns.loc[index]
    rows, lights = [], []
    for (name, dist, level), v in var.items():
        hits = (r < -v).astype(int)
        if level == 0.99:
            lights.append(traffic_light(hits).rename_axis("date").reset_index().assign(ticker=ticker, model=name, dist=dist))
        periods = {"full": hits}
        if ticker == "USO":
            periods |= {"pre-2020-04": hits[hits.index < SPLIT], "post-2020-04": hits[hits.index >= SPLIT]}
        for period, h in periods.items():
            if h.empty:  # a sample that ends before the split has no pre-split rows
                continue
            p = 1 - level
            rows.append(
                (ticker, name, dist, level, period, len(h), int(h.sum()), round(len(h) * p, 4),
                 kupiec(h.to_numpy(), p)[1], christoffersen(h.to_numpy())[1], conditional_coverage(h.to_numpy(), p)[1])
            )
    cols = ["ticker", "model", "dist", "level", "period", "n", "exceedances", "expected", "kupiec_p", "ind_p", "cc_p"]
    return pd.DataFrame(rows, columns=cols), pd.concat(lights)[["date", "ticker", "model", "dist", "exceedances", "zone"]], pd.concat(nus)[["date", "ticker", "model", "nu"]]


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

    parts, garch_params, var_parts, light_parts, nu_parts = [], [], [], [], []
    for t in TICKERS:
        fits = {}
        for make in (Rolling, EWMA, GARCH, HAR):  # fresh model per ticker
            model = make()
            f, params = walk_forward(returns[t].loc[rv.index].rename(t), rv[t], model)
            fits[f.name] = (model, f, params)
            parts.append(f.rename("forecast").reset_index().assign(ticker=t, model=f.name))
            if f.name == "garch":
                garch_params.append(params.reset_index().assign(ticker=t))
        vb, tl, nu = var_tables(returns[t].loc[rv.index].rename(t), rv[t], fits)
        var_parts.append(vb)
        light_parts.append(tl)
        nu_parts.append(nu)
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

    var_path = results / "var_backtest.csv"
    pd.concat(var_parts).to_csv(var_path, index=False)
    light_path = results / "traffic_light.csv"
    traffic = pd.concat(light_parts)
    traffic.to_csv(light_path, index=False)

    nu_path = results / "var_nu.csv"
    pd.concat(nu_parts).to_csv(nu_path, index=False)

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
        var_path,
        light_path,
        nu_path,
        checksums_path,
        *volatility_chart(rv, retrieved, charts),
        *forecast_chart(rv, forecasts, "ewma", retrieved, charts),
        *qlike_chart(losses, dm, retrieved, charts),
        *exceedance_chart(traffic, retrieved, charts),
    ]
