"""HAR model of realized variance (Corsi 2009): OLS on daily, weekly and monthly means of rv."""

import pandas as pd
import statsmodels.api as sm

WEEK, MONTH = 5, 22


class HAR:
    name = "har"
    floor = 1e-8
    min_history = MONTH  # smallest history length for which predict is defined

    def fit(self, returns: pd.Series, rv: pd.Series) -> dict:
        x = pd.DataFrame({"d": rv, "w": rv.rolling(WEEK).mean(), "m": rv.rolling(MONTH).mean()})
        # regressors at s against rv[s+1]; rows without 22 lags drop out
        data = pd.concat([x, rv.shift(-1).rename("y")], axis=1).dropna()
        res = sm.OLS(data["y"], sm.add_constant(data[["d", "w", "m"]])).fit()
        p = res.params
        return {"b0": float(p["const"]), "b_d": float(p["d"]), "b_w": float(p["w"]), "b_m": float(p["m"])}

    def predict(self, params: dict, returns: pd.Series, rv: pd.Series) -> float:
        last = rv.iloc[-MONTH:].to_numpy()
        value = params["b0"] + params["b_d"] * last[-1] + params["b_w"] * last[-WEEK:].mean() + params["b_m"] * last.mean()
        return max(float(value), self.floor)

    def in_sample_path(self, params: dict, returns: pd.Series, rv: pd.Series) -> pd.Series:
        """predict(rv[:s]) for every s in [min_history, len(rv)), indexed by rv.index[s]."""
        value = (
            params["b0"]
            + params["b_d"] * rv.shift(1)
            + params["b_w"] * rv.rolling(WEEK).mean().shift(1)
            + params["b_m"] * rv.rolling(MONTH).mean().shift(1)
        )
        return value.iloc[self.min_history :].clip(lower=self.floor)
