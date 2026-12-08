import time

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volvar.forecast import EWMA, Rolling, walk_forward
from volvar.har import HAR
from volvar.var import fit_nu, historical_var, model_nu, var_series


def make(n, seed=0):
    idx = pd.bdate_range("2005-01-03", periods=n)
    rng = np.random.default_rng(seed)
    r = pd.Series(rng.standard_t(5, n) * 0.01 * np.sqrt(3 / 5), index=idx)
    rv = (r**2 * rng.gamma(10, 0.1, n)).rename("rv")
    return r, rv


def test_fit_nu_recovers_5():
    z = stats.t.rvs(5, size=20000, random_state=11) * np.sqrt(3 / 5)
    assert fit_nu(z) == pytest.approx(5, abs=1.0)


def test_var_normal_hand_value():
    s2 = pd.Series([1e-4], index=pd.bdate_range("2020-01-01", periods=1))
    assert var_series(s2, 0.99, "normal").iloc[0] == pytest.approx(2.3263478740408408 * 0.01)


def test_var_t_hand_value():
    idx = pd.bdate_range("2020-01-01", periods=3)
    s2 = pd.Series(1e-4, index=idx)
    nu = pd.Series([5.0], index=idx[:1])  # forward-filled onto later days
    assert var_series(s2, 0.99, "t", nu).tolist() == pytest.approx([2.6064635693842786 * 0.01] * 3)


def test_historical_var_uses_past_only():
    r, _ = make(700)
    base = historical_var(r, 0.99)
    pert = r.copy()
    pert.iloc[600:] += 0.5
    out = historical_var(pert, 0.99)
    assert base.index[0] == r.index[500] and base.name == "hs"
    pd.testing.assert_series_equal(base.iloc[:100], out.iloc[:100])  # positions 500..599
    assert base.iloc[0] == pytest.approx(-np.quantile(r.iloc[250:500], 0.01))


def test_historical_var_rejects_first_before_window():
    r, _ = make(700)
    with pytest.raises(ValueError, match="at least window"):
        historical_var(r, 0.99, window=250, first=100)


@pytest.mark.parametrize("model", [Rolling(), EWMA(), HAR()])
def test_in_sample_path_equals_predict_loop(model):
    r, rv = make(600)
    params = model.fit(r, rv)
    path = model.in_sample_path(params, r, rv)
    assert path.index.equals(r.index[model.min_history :])
    loop = [model.predict(params, r.iloc[:s], rv.iloc[:s]) for s in range(model.min_history, len(r))]
    np.testing.assert_allclose(path.to_numpy(), loop, rtol=1e-10)


def test_model_nu_no_look_ahead():
    r, rv = make(1200)  # refit 20 sits at position 920: 420 z values, so the path branch is exercised
    _, params = walk_forward(r, rv, EWMA())
    base = model_nu(r, rv, EWMA(), params)
    i = r.index.get_loc(params.index[20])
    r2, rv2 = r.copy(), rv.copy()
    r2.iloc[i:] *= 3
    rv2.iloc[i:] *= 9
    pert = model_nu(r2, rv2, EWMA(), params)
    assert pert.iloc[20] == base.iloc[20]
    assert pert.iloc[:21].tolist() == base.iloc[:21].tolist()


def test_model_nu_short_history_fallback():
    r, rv = make(600)
    _, params = walk_forward(r, rv, EWMA())  # refit at 500: only 0 z values -> fallback
    got = model_nu(r, rv, EWMA(), params).iloc[0]
    x = r.iloc[:500].to_numpy()
    assert got == pytest.approx(fit_nu(x / np.sqrt(np.mean(x**2))))


def test_model_nu_garch_uses_params():
    params = pd.DataFrame({"nu": [6.0, 7.0]}, index=pd.Index(pd.bdate_range("2010-01-01", periods=2), name="date"))
    r, rv = make(10)
    assert model_nu(r, rv, None, params).tolist() == [6.0, 7.0]


@pytest.mark.parametrize("model", [Rolling(), EWMA(), HAR()])
def test_model_nu_speed_and_range(model):
    r, rv = make(4700)
    _, params = walk_forward(r, rv, model)
    t0 = time.perf_counter()
    nu = model_nu(r, rv, model, params)
    dt = time.perf_counter() - t0
    assert nu.between(2.05, 200).all() and dt < 60
