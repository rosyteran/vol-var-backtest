import numpy as np
import pandas as pd
import pytest

from volvar.forecast import EWMA, Rolling, walk_forward


def make(n, seed=0):
    idx = pd.bdate_range("2015-01-01", periods=n)
    rng = np.random.default_rng(seed)
    r = pd.Series(rng.normal(0, 0.01, n), index=idx)
    return r, r**2


def test_rolling_is_mean_of_last_20_squares():
    r = pd.Series(0.01 * np.arange(1, 31))
    assert Rolling().predict({}, r, r**2) == pytest.approx(np.mean(r.to_numpy()[-20:] ** 2))


def test_ewma_matches_recursion():
    r, rv = make(600)
    x = r.to_numpy() ** 2
    s = x[:500].mean()
    for v in x[500:]:
        s = 0.94 * s + 0.06 * v
    assert EWMA().predict({}, r, rv) == pytest.approx(s, rel=1e-15)


def test_walk_forward_shapes():
    r, rv = make(600)
    f, p = walk_forward(r, rv, Rolling())
    assert len(f) == 100 and f.index[0] == r.index[500] and f.name == "rolling"
    assert list(p.index) == [r.index[i] for i in (500, 521, 542, 563, 584)]
    assert p.index.name == "date"


@pytest.mark.parametrize("model", [Rolling(), EWMA()])
def test_no_look_ahead(model):
    r, rv = make(600)
    base, _ = walk_forward(r, rv, model)
    r2, rv2 = r.copy(), rv.copy()
    r2.iloc[551:] *= 10
    rv2.iloc[551:] *= 10
    alt, _ = walk_forward(r2, rv2, model)
    # forecast at position 551 uses data through 550, so it still matches
    pd.testing.assert_series_equal(base.iloc[:52], alt.iloc[:52])
    assert not (base.iloc[52:] == alt.iloc[52:]).any()


def test_walk_forward_rejects_mismatched_index():
    r, rv = make(600)
    with pytest.raises(ValueError):
        walk_forward(r, rv.iloc[1:], Rolling())


def test_walk_forward_rejects_short_history():
    r, rv = make(500)
    with pytest.raises(ValueError, match="need more than 500 observations"):
        walk_forward(r, rv, Rolling())


def test_stub_model_sees_history_up_to_last_refit():
    class Stub:
        name = "stub"

        def fit(self, returns, rv):
            return {"n": len(returns)}

        def predict(self, params, returns, rv):
            return float(params["n"])

    r, rv = make(600)
    f, p = walk_forward(r, rv, Stub())
    assert list(p["n"]) == [500, 521, 542, 563, 584]
    expected = [500 + 21 * (i // 21) for i in range(100)]
    assert list(f) == expected
