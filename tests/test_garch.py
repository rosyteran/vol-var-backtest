import math

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning
from arch.univariate import GARCH as ArchGARCH, StudentsT, ZeroMean

import volvar.garch as garch_mod
from volvar.forecast import walk_forward
from volvar.garch import GARCH


def simulate(n=3000, seed=7):
    model = ZeroMean(volatility=ArchGARCH(1, 0, 1), distribution=StudentsT(seed=np.random.default_rng(seed)))
    sim = model.simulate([0.05, 0.08, 0.90, 6.0], n)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(sim["data"].to_numpy() / 100, index=idx)


def test_garch_recovers_simulated_params():
    r = simulate()
    p = GARCH().fit(r, r**2)
    assert p["converged"]
    assert p["alpha"] == pytest.approx(0.08, abs=0.04)
    assert p["beta"] == pytest.approx(0.90, abs=0.05)
    assert p["nu"] == pytest.approx(6, abs=2.5)


def test_garch_predict_matches_recursion():
    r = simulate(600, seed=1)
    params = {"omega": 0.02, "alpha": 0.07, "beta": 0.91, "nu": 6.0, "converged": True}
    x = (100 * r.to_numpy()) ** 2
    w = 0.94 ** np.arange(75)
    bc = np.sum(x[:75] * w / w.sum())
    s = bc  # arch starts the recursion with the backcast in place of the pre-sample variance and r^2
    prev = bc
    for v in [*x, None]:  # last pass gives the variance after the final observation
        s = params["omega"] + params["alpha"] * prev + params["beta"] * s
        prev = v
    assert GARCH().predict(params, r, r**2) == pytest.approx(s / 100**2, rel=1e-10)


def test_no_look_ahead_garch():
    r = simulate(650, seed=2)
    base, _ = walk_forward(r, r**2, GARCH())
    r2 = r.copy()
    r2.iloc[551:] *= 10
    alt, _ = walk_forward(r2, r2**2, GARCH())
    pd.testing.assert_series_equal(base.iloc[:52], alt.iloc[:52])
    assert not (base.iloc[52:] == alt.iloc[52:]).any()


def test_refit_only_every_21():
    r = simulate(650, seed=3)
    model = GARCH()
    calls = []
    real = model.fit
    model.fit = lambda a, b: calls.append(len(a)) or real(a, b)
    walk_forward(r, r**2, model)
    assert len(calls) == math.ceil(150 / 21) == 8


def test_garch_predict_matches_arch_forecast():
    r = simulate(600, seed=4)
    res = arch_model(100 * r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    p = res.params
    params = {"omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"], "nu": p["nu"]}
    expected = res.forecast(horizon=1).variance.iloc[-1, 0] / 100**2
    assert GARCH().predict(params, r, r**2) == pytest.approx(expected, rel=1e-8)


def test_fit_fallback_on_non_convergence(monkeypatch):
    r = simulate(600, seed=5)
    good = GARCH()
    first = good.fit(r, r**2)
    assert first["converged"]

    real = garch_mod.arch_model

    def one_iteration(*a, **k):
        m = real(*a, **k)
        fit = m.fit
        m.fit = lambda **kw: fit(options={"maxiter": 1}, **kw)
        return m

    monkeypatch.setattr(garch_mod, "arch_model", one_iteration)
    with pytest.warns(ConvergenceWarning):
        again = good.fit(r.iloc[:400], r.iloc[:400] ** 2)
    assert again == {**first, "converged": False}
    with pytest.warns(ConvergenceWarning):
        fresh = GARCH().fit(r, r**2)
    assert fresh["converged"] is False and fresh["omega"] != first["omega"]
