import numpy as np
import pandas as pd
import pytest

from volvar.realized import garman_klass, log_returns, overnight_squared, realized_variance

COLS = ["open", "high", "low", "close"]
DATES = pd.to_datetime(["2020-01-02", "2020-01-03"])


@pytest.fixture
def two_days():
    return pd.DataFrame(
        [[100.0, 110.0, 95.0, 105.0], [102.0, 106.0, 101.0, 104.0]],
        index=DATES,
        columns=COLS,
    )


@pytest.fixture
def flat_days():
    return pd.DataFrame(
        [[100.0, 110.0, 95.0, 105.0], [105.0, 105.0, 105.0, 105.0]],
        index=DATES,
        columns=COLS,
    )


def test_garman_klass_matches_hand_values(two_days):
    assert garman_klass(two_days).tolist() == pytest.approx([0.0098267233, 0.0010216855], abs=1e-9)


def test_overnight_uses_previous_close(two_days):
    assert overnight_squared(two_days).iloc[-1] == pytest.approx(0.0008402773, abs=1e-9)


def test_realized_variance_starts_on_day_two_without_nan(two_days):
    rv = realized_variance(two_days)
    assert list(rv.index) == [two_days.index[1]]
    assert rv.iloc[0] == pytest.approx(0.0018619628, abs=1e-9)
    assert not rv.isna().any()


def test_flat_day_has_zero_variance(flat_days):
    # day 2: open = high = low = close = previous close
    assert realized_variance(flat_days).iloc[0] == 0.0


def test_log_returns_hand_values():
    out = log_returns(pd.Series([100.0, 110.0, 99.0]))
    assert out.to_numpy() == pytest.approx([np.log(1.1), np.log(0.9)], abs=1e-12)
    assert list(out.index) == [1, 2]
