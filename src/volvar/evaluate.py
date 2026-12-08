"""Forecast losses, Diebold-Mariano test with Newey-West variance, Holm correction."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

YEARS = ("2008", "2020", "2022")
SPLIT = pd.Timestamp("2020-04-01")


def qlike(rv: pd.Series, f: pd.Series) -> pd.Series:
    if rv.isna().any():
        raise ValueError("qlike: rv contains NaN")
    if f.isna().any():
        raise ValueError("qlike: forecast contains NaN")
    if (rv <= 0).any():
        raise ValueError("qlike needs rv > 0")
    if (f <= 0).any():
        raise ValueError("qlike needs forecast > 0")
    return rv / f - np.log(rv / f) - 1


def qlike_shifted(y: pd.Series, f: pd.Series) -> pd.Series:
    """y/f + ln f, defined at y = 0 (f must be > 0).

    QLIKE is y/f - ln(y/f) - 1 = (y/f + ln f) - ln y - 1, so the two differ only by
    a term that depends on y alone. Within one target they rank models identically,
    and loss differences between models are equal. Use it when y can be zero, as
    with squared returns.
    """
    if y.isna().any() or f.isna().any():
        raise ValueError("qlike_shifted: NaN in target or forecast")
    if (y < 0).any():
        raise ValueError("qlike_shifted needs y >= 0")
    if (f <= 0).any():
        raise ValueError("qlike_shifted needs forecast > 0")
    return y / f + np.log(f)


def mse(rv: pd.Series, f: pd.Series) -> pd.Series:
    return (rv - f) ** 2


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lag: int | None = None) -> tuple[float, float]:
    """DM stat and two-sided normal p; negative stat means a has the lower loss."""
    d = (loss_a - loss_b).to_numpy(float)
    n = len(d)
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    dc = d - d.mean()
    s = dc @ dc / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    # constant d (up to float rounding): no variance to test against, never report p = 0
    if s <= 1e-12 * max(np.mean(d**2), 1e-300):
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(s / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def holm(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)  # nan stays in place; family size still counts it
    idx = np.flatnonzero(~np.isnan(p))
    order = idx[np.argsort(p[idx])]
    adj = np.maximum.accumulate((len(p) - np.arange(len(order))) * p[order])
    out[order] = np.minimum(adj, 1)
    return out


def _losses(rv: pd.DataFrame, forecasts: pd.DataFrame, loss=qlike, loss_name: str = "qlike") -> pd.DataFrame:
    """Per (date, ticker, model) losses, aligned on date and ticker. rv is the wide target."""
    long = rv.rename_axis("date").stack().rename("rv").reset_index(name="rv")
    long.columns = ["date", "ticker", "rv"]
    df = forecasts.merge(long, on=["date", "ticker"], how="inner")
    df[loss_name] = loss(df["rv"], df["forecast"])
    df["mse"] = mse(df["rv"], df["forecast"])
    return df


def loss_table(rv: pd.DataFrame, forecasts: pd.DataFrame, loss=qlike, loss_name: str = "qlike") -> pd.DataFrame:
    """Mean loss and MSE by period. rv is the wide target; pass loss=qlike_shifted for targets that can be 0."""
    df = _losses(rv, forecasts, loss, loss_name)
    rows = []

    def add(ticker, model, period, sub):
        if len(sub):
            rows.append((ticker, model, period, len(sub), sub[loss_name].mean(), sub["mse"].mean()))

    for (ticker, model), g in df.groupby(["ticker", "model"], sort=False):
        add(ticker, model, "full", g)
        for y in YEARS:
            add(ticker, model, y, g[g["date"].dt.year == int(y)])
        if ticker == "USO":
            add(ticker, model, "pre-2020-04", g[g["date"] < SPLIT])
            add(ticker, model, "post-2020-04", g[g["date"] >= SPLIT])
    for model, g in df.groupby("model", sort=False):
        add("all", model, "full", g)
        add("all_ex_uso", model, "full", g[g["ticker"] != "USO"])
    return pd.DataFrame(rows, columns=["ticker", "model", "period", "n", loss_name, "mse"])


def dm_table(rv: pd.DataFrame, forecasts: pd.DataFrame, models: Sequence[str], vs: str = "ewma") -> pd.DataFrame:
    df = _losses(rv, forecasts)
    rows = []
    for ticker, g in df.groupby("ticker", sort=False):
        q = g.pivot(index="date", columns="model", values="qlike")
        for model in models:
            pair = q[[model, vs]].dropna()
            stat, p = diebold_mariano(pair[model], pair[vs])
            rows.append((ticker, model, vs, stat, p))
    out = pd.DataFrame(rows, columns=["ticker", "model", "vs", "dm_stat", "p_value"])
    out["p_holm"] = holm(out["p_value"])
    out["family_size"] = len(out)
    return out
