"""Daily realized variance: overnight gap squared plus Garman-Klass intraday."""

import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


def garman_klass(prices: pd.DataFrame) -> pd.Series:
    hl = np.log(prices["high"] / prices["low"])
    co = np.log(prices["close"] / prices["open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def overnight_squared(prices: pd.DataFrame) -> pd.Series:
    return np.log(prices["open"] / prices["close"].shift(1)) ** 2


def realized_variance(prices: pd.DataFrame) -> pd.Series:
    return (overnight_squared(prices) + garman_klass(prices)).iloc[1:]
