"""Walk-forward 1-day-ahead variance forecasts and the two baseline models."""

from typing import Protocol

import pandas as pd


class Model(Protocol):
    name: str

    def fit(self, returns: pd.Series, rv: pd.Series) -> dict:
        """Fit on data before the forecast day only."""

    def predict(self, params: dict, returns: pd.Series, rv: pd.Series) -> float:
        """Variance for the day after the last observation."""


class Rolling:
    name = "rolling"
    window = 20
    min_history = 20  # smallest history length for which predict is defined

    def fit(self, returns: pd.Series, rv: pd.Series) -> dict:
        return {}

    def predict(self, params: dict, returns: pd.Series, rv: pd.Series) -> float:
        return float((returns.iloc[-self.window :] ** 2).mean())

    def in_sample_path(self, params: dict, returns: pd.Series, rv: pd.Series) -> pd.Series:
        """predict(returns[:s]) for every s in [min_history, len(returns)), indexed by returns.index[s]."""
        return (returns**2).rolling(self.window).mean().shift(1).iloc[self.min_history :]


class EWMA:
    name = "ewma"
    lam = 0.94
    seed_n = 500
    min_history = seed_n

    def fit(self, returns: pd.Series, rv: pd.Series) -> dict:
        return {}

    def predict(self, params: dict, returns: pd.Series, rv: pd.Series) -> float:
        sq = returns.to_numpy() ** 2
        seeded = pd.Series([sq[: self.seed_n].mean(), *sq[self.seed_n :]])
        return float(seeded.ewm(alpha=1 - self.lam, adjust=False).mean().iloc[-1])

    def in_sample_path(self, params: dict, returns: pd.Series, rv: pd.Series) -> pd.Series:
        """predict(returns[:s]) for every s in [min_history, len(returns)), indexed by returns.index[s]."""
        sq = returns.to_numpy() ** 2
        seeded = pd.Series([sq[: self.seed_n].mean(), *sq[self.seed_n :]])
        path = seeded.ewm(alpha=1 - self.lam, adjust=False).mean().iloc[:-1]  # element k is the forecast for s = seed_n + k
        return pd.Series(path.to_numpy(), index=returns.index[self.seed_n :])


def walk_forward(
    returns: pd.Series, rv: pd.Series, model: Model, first: int = 500, refit: int = 21
) -> tuple[pd.Series, pd.DataFrame]:
    """Forecast each position i >= first from returns.iloc[:i]; refit when (i - first) % refit == 0."""
    if not returns.index.equals(rv.index):
        raise ValueError("returns and rv must share one index")
    if len(returns) <= first:
        raise ValueError(f"need more than {first} observations")
    forecasts, rows, dates, params = [], [], [], {}
    for i in range(first, len(returns)):
        r, v = returns.iloc[:i], rv.iloc[:i]
        if (i - first) % refit == 0:
            params = model.fit(r, v)
            rows.append(params)
            dates.append(returns.index[i])
        forecasts.append(model.predict(params, r, v))
    table = pd.DataFrame(rows, index=pd.Index(dates, name="date"))
    return pd.Series(forecasts, index=returns.index[first:], name=model.name), table
