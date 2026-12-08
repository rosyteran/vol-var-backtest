import numpy as np
import pandas as pd
import pytest

from volvar.backtest import christoffersen, conditional_coverage, kupiec, traffic_light

H20 = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0])


def hits_n(n, k):
    h = np.zeros(n, dtype=int)
    h[:k] = 1
    return h


def test_kupiec_hand():
    lr, p = kupiec(hits_n(250, 5), 0.01)
    assert lr == pytest.approx(1.956809788230622, abs=1e-9)
    assert p == pytest.approx(0.1618549171960387, abs=1e-9)


def test_kupiec_zero_hits():
    lr, p = kupiec(hits_n(250, 0), 0.01)
    assert lr == pytest.approx(5.025167926750726, abs=1e-9)
    assert p == pytest.approx(0.024981503053449684, abs=1e-9)


def test_christoffersen_hand():
    lr, p = christoffersen(H20)
    assert lr == pytest.approx(3.6873232725884755, abs=1e-9)
    assert p == pytest.approx(0.05482753814965298, abs=1e-9)


def test_christoffersen_hand_asymmetric():
    # Series ends in a hit, so n01 = 3 differs from n10 = 2. Pairs: n00=8, n01=3, n10=2, n11=1 (14 pairs).
    # pi = 4/14, p01 = 3/11, p11 = 1/3. LR = -2 (ll0 - ll1) with
    # ll0 = 10 ln(1-pi) + 4 ln(pi), ll1 = 8 ln(1-p01) + 3 ln(p01) + 2 ln(1-p11) + 1 ln(p11);
    # p = scipy.stats.chi2.sf(LR, 1). Computed apart from the module, with plain pair counts.
    h = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1])
    lr, p = christoffersen(h)
    assert lr == pytest.approx(0.04150586794020583, abs=1e-9)
    assert p == pytest.approx(0.8385645834540308, abs=1e-9)


def test_cc_hand():
    lr, p = conditional_coverage(H20, 0.05)
    assert lr == pytest.approx(12.690039055002568, abs=1e-9)
    assert p == pytest.approx(0.001755468462470369, abs=1e-9)


def test_christoffersen_no_hits():
    assert christoffersen(np.zeros(100, dtype=int)) == (0.0, 1.0)


def test_all_hits_and_last_day_hit_are_finite():
    last = np.zeros(50, dtype=int)
    last[-1] = 1  # n10 = n11 = 0
    for h in (np.ones(50, dtype=int), last):
        for lr, p in (kupiec(h, 0.01), christoffersen(h), conditional_coverage(h, 0.01)):
            assert np.isfinite(lr) and lr >= 0 and 0 <= p <= 1


@pytest.mark.parametrize("bad", [np.array([]), np.array([0, 2, 1]), np.array([0, -1])])
def test_bad_hits_raise(bad):
    with pytest.raises(ValueError):
        kupiec(bad, 0.01)


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5])
def test_bad_p_raises(p):
    with pytest.raises(ValueError):
        kupiec(hits_n(10, 1), p)
    with pytest.raises(ValueError):
        conditional_coverage(hits_n(10, 1), p)


def test_traffic_light_edges():
    idx = pd.bdate_range("2020-01-01", periods=250)
    out = {}
    for k in (4, 5, 9, 10):
        h = pd.Series(0, index=idx)
        h.iloc[:k] = 1
        out[k] = traffic_light(h).iloc[0]
    assert [out[k]["zone"] for k in (4, 5, 9, 10)] == ["green", "yellow", "yellow", "red"]
    assert [out[k]["exceedances"] for k in (4, 5, 9, 10)] == [4, 5, 9, 10]


def test_traffic_light_window_alignment():
    idx = pd.bdate_range("2020-01-01", periods=300)
    h = pd.Series(0, index=idx)
    h.iloc[0] = 1  # leaves the window at day 250
    tl = traffic_light(h)
    assert tl.index[0] == idx[249] and len(tl) == 51
    assert tl["exceedances"].iloc[0] == 1 and tl["exceedances"].iloc[1] == 0
