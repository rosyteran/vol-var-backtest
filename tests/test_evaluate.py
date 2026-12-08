import numpy as np
import pandas as pd
import pytest

from volvar.evaluate import diebold_mariano, dm_table, holm, loss_table, mse, qlike, qlike_shifted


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


def test_dm_newey_west_lag1_hand_value():
    # d = [1,3,2,5,4], mean 3, dc = [-2,0,-1,2,1]; n = 5
    # gamma0 = 10/5 = 2; gamma1 = (0 + 0 - 2 + 2)/5 = 0; S = 2; stat = 3 / sqrt(2/5)
    stat, p = diebold_mariano(pd.Series([1.0, 3, 2, 5, 4]), pd.Series([0.0] * 5), lag=1)
    assert stat == pytest.approx(3 / np.sqrt(2 / 5), abs=1e-12)
    assert 0 < p < 1


def test_qlike_rejects_nan():
    ok = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError, match="rv contains NaN"):
        qlike(pd.Series([1.0, np.nan]), ok)
    with pytest.raises(ValueError, match="forecast contains NaN"):
        qlike(ok, pd.Series([np.nan, 1.0]))


def test_dm_newey_west_lag1_nonzero_autocovariance():
    # d = [1,2,4,3,6]: gamma1 != 0, so this fails if the lag term is dropped
    d = np.array([1.0, 2, 4, 3, 6])
    dc = d - d.mean()
    g0, g1 = dc @ dc / 5, dc[1:] @ dc[:-1] / 5
    expected = d.mean() / np.sqrt((g0 + 2 * 0.5 * g1) / 5)
    stat, _ = diebold_mariano(pd.Series(d), pd.Series([0.0] * 5), lag=1)
    assert stat == pytest.approx(expected, abs=1e-12)
    assert g1 != 0


def test_qlike_shifted_hand_value_and_zero_target():
    # y=2, f=1: 2/1 + ln 1 = 2; y=0, f=e: 0 + 1 = 1
    out = qlike_shifted(pd.Series([2.0, 0.0]), pd.Series([1.0, np.e]))
    assert out.tolist() == pytest.approx([2.0, 1.0])
    with pytest.raises(ValueError, match="forecast"):
        qlike_shifted(pd.Series([1.0]), pd.Series([0.0]))


def test_qlike_shifted_differs_from_qlike_by_function_of_y_only():
    y, f1, f2 = pd.Series([1.0, 3.0]), pd.Series([2.0, 2.0]), pd.Series([0.5, 4.0])
    assert (qlike(y, f1) - qlike(y, f2)).tolist() == pytest.approx((qlike_shifted(y, f1) - qlike_shifted(y, f2)).tolist())


def test_loss_table_shifted_on_zero_target():
    idx = pd.bdate_range("2020-01-01", periods=3, name="date")
    target = pd.DataFrame({"X": [0.0, 1.0, 2.0]}, index=idx)
    fc = pd.DataFrame({"date": idx, "ticker": "X", "model": "m", "forecast": [1.0, 1.0, 1.0]})
    out = loss_table(target, fc, qlike_shifted, "qlike_shifted")
    assert list(out.columns) == ["ticker", "model", "period", "n", "qlike_shifted", "mse"]
    assert out[(out.ticker == "X") & (out.period == "full")]["qlike_shifted"].iloc[0] == pytest.approx(1.0)


def test_qlike_shifted_rejects_negative_target():
    with pytest.raises(ValueError, match="y >= 0"):
        qlike_shifted(pd.Series([-1.0]), pd.Series([1.0]))
    with pytest.raises(ValueError, match="forecast"):
        qlike_shifted(pd.Series([1.0]), pd.Series([-1.0]))
