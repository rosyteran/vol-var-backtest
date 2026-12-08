"""VaR backtests on a 0/1 hit series (1 = loss beyond VaR): Kupiec, Christoffersen, Basel traffic light."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy  # xlogy(0, 0) = 0, the 0·log 0 = 0 convention


def _hits(hits) -> np.ndarray:
    h = np.asarray(hits)
    if h.size == 0 or not np.isin(h, (0, 1)).all():
        raise ValueError("hits must be a non-empty 0/1 array")
    return h.astype(int)


def _pof(h: np.ndarray, p: float) -> float:
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    n, x = h.size, h.sum()
    q = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - q) + xlogy(x, q)
    return max(0.0, float(-2 * (ll0 - ll1)))


def _ind(h: np.ndarray) -> float:
    a, b = h[:-1], h[1:]  # consecutive pairs (t-1, t)
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    p01 = n01 / max(n00 + n01, 1)  # an empty row has zero counts, so xlogy gives 0 whatever p is
    p11 = n11 / max(n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    return max(0.0, float(-2 * (ll0 - ll1)))


def kupiec(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Proportion-of-failures LR and its chi2(1) p-value."""
    lr = _pof(_hits(hits), p)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Independence LR from the transition counts, chi2(1) p-value."""
    lr = _ind(_hits(hits))
    return lr, float(stats.chi2.sf(lr, 1))


def conditional_coverage(hits: np.ndarray, p: float) -> tuple[float, float]:
    """LR_pof + LR_ind, chi2(2) p-value."""
    h = _hits(hits)
    lr = _pof(h, p) + _ind(h)
    return lr, float(stats.chi2.sf(lr, 2))


def traffic_light(hits: pd.Series, window: int = 250) -> pd.DataFrame:
    """Hits in the `window` days ending at each day, and the Basel zone (green 0-4, yellow 5-9, red 10+)."""
    ex = hits.rolling(window).sum().dropna().astype(int)
    zone = pd.cut(ex, [-1, 4, 9, np.inf], labels=["green", "yellow", "red"]).astype(str)
    return pd.DataFrame({"exceedances": ex, "zone": zone})
