import numpy as np
import pandas as pd
import pytest

from volvar.forecast import walk_forward
from volvar.har import HAR


def simulate_har(n=4000, seed=3, b0=1e-6, bd=0.4, bw=0.3, bm=0.2):
    rng = np.random.default_rng(seed)
    rv = np.full(n, b0 / (1 - bd - bw - bm))
    for t in range(22, n):
        mean = b0 + bd * rv[t - 1] + bw * rv[t - 5 : t].mean() + bm * rv[t - 22 : t].mean()
        rv[t] = mean * rng.gamma(10, 0.1)  # mean-one positive noise keeps rv > 0 and E[rv | past] = mean
    return pd.Series(rv, index=pd.bdate_range("2000-01-03", periods=n))


def test_har_recovers_coefficients():
    rv = simulate_har()
    p = HAR().fit(rv, rv)
    assert p["b0"] == pytest.approx(1e-6, abs=1e-5)
    assert p["b_d"] == pytest.approx(0.4, abs=0.05)
    assert p["b_w"] == pytest.approx(0.3, abs=0.05)
    assert p["b_m"] == pytest.approx(0.2, abs=0.05)


def test_har_floor():
    rv = simulate_har(100)
    params = {"b0": -1.0, "b_d": 0.0, "b_w": 0.0, "b_m": 0.0}
    assert HAR().predict(params, rv, rv) == 1e-8


def test_har_predict_uses_last_regressors():
    rv = simulate_har(100)
    params = {"b0": 1e-6, "b_d": 0.4, "b_w": 0.3, "b_m": 0.2}
    expect = 1e-6 + 0.4 * rv.iloc[-1] + 0.3 * rv.iloc[-5:].mean() + 0.2 * rv.iloc[-22:].mean()
    assert HAR().predict(params, rv, rv) == pytest.approx(expect)


def test_no_look_ahead_har():
    rv = simulate_har(600)
    r = rv * 0
    rv2 = rv.copy()
    rv2.iloc[551:] *= 3
    base, _ = walk_forward(r, rv, HAR())
    alt, _ = walk_forward(r, rv2, HAR())
    # forecast at position 551 uses data through 550, so it still matches
    pd.testing.assert_series_equal(base.iloc[:52], alt.iloc[:52])
    assert not (base.iloc[52:] == alt.iloc[52:]).any()
