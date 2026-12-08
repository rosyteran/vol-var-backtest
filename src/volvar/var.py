"""1-day Value at Risk from variance forecasts (normal and Student-t) and historical simulation."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from volvar.forecast import Model

MIN_Z = 250  # fewer standardized returns than this and the in-sample fit of nu is too thin


def fit_nu(z: np.ndarray) -> float:
    """MLE of nu for the unit-variance Student t."""
    z = np.asarray(z, dtype=float)

    def nll(nu: float) -> float:
        ll = (
            gammaln((nu + 1) / 2)
            - gammaln(nu / 2)
            - 0.5 * np.log(np.pi * (nu - 2))
            - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2))
        )
        return -float(ll.sum())

    return float(minimize_scalar(nll, bounds=(2.05, 200), method="bounded").x)


def model_nu(
    returns: pd.Series, rv: pd.Series, model: Model, params: pd.DataFrame, first: int = 500
) -> pd.Series:
    """nu at each refit date, fitted only on data before that date.

    GARCH carries its own nu. Other models: z = return / sqrt(in-sample sigma2 path under the params
    fitted at that refit) over the positions before the refit; too few of them -> returns scaled by
    their own RMS. `first` is unused: each model's min_history sets where its path starts.
    """
    if "nu" in params.columns:
        return params["nu"].rename("nu")
    out = []
    for date, row in params.iterrows():
        i = returns.index.get_loc(date)
        path = model.in_sample_path(row.to_dict(), returns.iloc[:i], rv.iloc[:i])
        z = (returns.iloc[:i].loc[path.index] / np.sqrt(path)).to_numpy()
        if len(z) < MIN_Z:
            r = returns.iloc[:i].to_numpy()
            z = r / np.sqrt(np.mean(r**2))
        out.append(fit_nu(z))
    return pd.Series(out, index=params.index, name="nu")


def var_series(sigma2: pd.Series, level: float, dist: str, nu: pd.Series | None = None) -> pd.Series:
    """Positive VaR (a loss). dist is "normal" or "t"; nu is indexed by refit date."""
    sigma = np.sqrt(sigma2)
    if dist == "normal":
        return stats.norm.ppf(level) * sigma
    if dist == "t":
        n = nu.reindex(nu.index.union(sigma2.index)).ffill().reindex(sigma2.index)
        return stats.t.ppf(level, n) * np.sqrt((n - 2) / n) * sigma
    raise ValueError(f"dist must be 'normal' or 't', got {dist!r}")


def historical_var(returns: pd.Series, level: float, window: int = 250, first: int = 500) -> pd.Series:
    """250-day historical simulation: minus the (1 - level) quantile of the previous `window` returns."""
    if first < window:
        raise ValueError(f"first ({first}) must be at least window ({window}): the quantile needs a full window")
    r = returns.to_numpy()
    wins = np.lib.stride_tricks.sliding_window_view(r, window)  # wins[j] = r[j : j + window]
    values = [-np.quantile(wins[i - window], 1 - level) for i in range(first, len(r))]
    return pd.Series(values, index=returns.index[first:], name="hs")
