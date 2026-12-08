"""GARCH(1,1) with Student-t errors and a zero mean, fitted with arch."""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.signal import lfilter

SCALE = 100  # arch fits better on percent returns


class GARCH:
    name = "garch"

    def __init__(self) -> None:
        self._last_good: dict | None = None

    def fit(self, returns: pd.Series, rv: pd.Series) -> dict:
        res = arch_model(SCALE * returns, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        p = res.params
        params = {
            "omega": float(p["omega"]),
            "alpha": float(p["alpha[1]"]),
            "beta": float(p["beta[1]"]),
            "nu": float(p["nu"]),
            "converged": res.convergence_flag == 0,
        }
        if res.convergence_flag == 0:
            self._last_good = params
            return params
        return {**(self._last_good or params), "converged": False}

    def predict(self, params: dict, returns: pd.Series, rv: pd.Series) -> float:
        """Variance recursion with fixed params, started from arch's backcast; C-level via lfilter."""
        r2 = (SCALE * returns.to_numpy()) ** 2
        tau = min(75, len(r2))
        w = 0.94 ** np.arange(tau)
        backcast = float(np.sum(r2[:tau] * w / w.sum()))
        beta = params["beta"]
        u = params["omega"] + params["alpha"] * np.concatenate([[backcast], r2])
        y, _ = lfilter([1.0], [1.0, -beta], u, zi=[beta * backcast])
        return float(y[-1]) / SCALE**2
