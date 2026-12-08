import numpy as np
import pandas as pd
import pytest

from volvar.evaluate import diebold_mariano, dm_table, holm, loss_table, mse, qlike


def test_qlike_zero_when_perfect():
    s = pd.Series([1.0, 2.0, 3.0])
    assert (qlike(s, s) == 0).all()


def test_qlike_hand_value():
    out = qlike(pd.Series([2.0]), pd.Series([1.0]))
    assert out.iloc[0] == pytest.approx(0.30685281944)


def test_qlike_rejects_non_positive():
    with pytest.raises(ValueError, match="rv"):
        qlike(pd.Series([0.0, 1.0]), pd.Series([1.0, 1.0]))
    with pytest.raises(ValueError, match="forecast"):
        qlike(pd.Series([1.0]), pd.Series([0.0]))


def test_mse():
    assert mse(pd.Series([3.0]), pd.Series([1.0])).iloc[0] == 4.0


def test_dm_lag0_hand_value():
    a = pd.Series([1.0, 2.0, 3.0, 4.0])
    stat, p = diebold_mariano(a, pd.Series(np.zeros(4)), lag=0)
    assert stat == pytest.approx(4.47213595499958)
    assert 0 < p < 0.001


def test_dm_sign():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.uniform(1, 2, 200))
    a = b - 0.5 + pd.Series(rng.normal(0, 0.1, 200))
    assert diebold_mariano(a, b)[0] < 0


def test_holm_hand_values():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def _synthetic():
    dates = pd.bdate_range("2007-06-01", "2022-12-30", name="date")
    rng = np.random.default_rng(1)
    rv = pd.DataFrame(rng.uniform(1e-5, 1e-4, (len(dates), 2)), index=dates, columns=["SPY", "USO"])
    rows = [
        pd.DataFrame({"date": dates, "ticker": t, "model": m,
                      "forecast": rv[t].to_numpy() * rng.uniform(0.7, 1.4, len(dates))})
        for t in rv.columns for m in ("ewma", "rolling")
    ]
    return rv, pd.concat(rows, ignore_index=True)


def test_loss_table_periods():
    rv, fc = _synthetic()
    t = loss_table(rv, fc)
    assert list(t.columns) == ["ticker", "model", "period", "n", "qlike", "mse"]
    periods = lambda tk: set(t[t.ticker == tk].period)
    assert periods("SPY") == {"full", "2008", "2020", "2022"}
    assert periods("USO") == {"full", "2008", "2020", "2022", "pre-2020-04", "post-2020-04"}
    assert periods("all") == periods("all_ex_uso") == {"full"}
    full = t[(t.period == "full") & (t.model == "ewma")].set_index("ticker")
    assert full.loc["all", "n"] == full.loc["SPY", "n"] + full.loc["USO", "n"]
    assert full.loc["all_ex_uso", "n"] == full.loc["SPY", "n"]


def test_dm_table():
    rv, fc = _synthetic()
    t = dm_table(rv, fc, ["rolling"])
    assert len(t) == 2 and (t.family_size == 2).all()
    assert (t.p_holm >= t.p_value).all() and (t.vs == "ewma").all()


@pytest.mark.parametrize("c", [0.0, 0.5, 0.1, 0.3, -0.7])
def test_dm_constant_d_is_nan_without_warning(c):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stat, p = diebold_mariano(pd.Series(np.full(50, c)), pd.Series(np.zeros(50)))
    assert np.isnan(stat) and np.isnan(p)


def test_holm_keeps_nan_in_place():
    np.testing.assert_allclose(holm([0.01, np.nan, 0.04]), [0.03, np.nan, 0.08])
