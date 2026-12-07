"""Chart 01: rolling realized volatility, one panel per asset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows, also under tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volvar.style import THEMES, end_label, themed

SOURCE = "Yahoo Finance via yfinance, adjusted daily prices"


def annualized_vol(rv: pd.Series) -> pd.Series:
    """21-day rolling realized volatility, annualized, in percent."""
    return 100 * np.sqrt(252 * rv.rolling(21).mean())


def volatility_chart(rv: pd.DataFrame, retrieved: str, charts: Path) -> list[Path]:
    vol = rv.apply(annualized_vol).dropna()
    paths = []
    for theme in THEMES:
        with themed(theme):
            fig, axes = plt.subplots(len(vol.columns), 1, sharex=True, figsize=(10, 8), dpi=100)
            fig.subplots_adjust(left=0.08, right=0.86, top=0.85, bottom=0.07, hspace=0.25)
            fig.text(0.08, 0.95, "Volatility comes in clusters", fontsize=16, fontweight="bold", color=theme.text)
            subtitle = f"21-day realized volatility, annualized %, daily data retrieved {retrieved}"
            fig.text(0.08, 0.91, subtitle, fontsize=11, color=theme.text_secondary)
            fig.text(0.08, 0.015, f"Source: {SOURCE}", fontsize=9, color=theme.text_secondary)
            for ax, ticker in zip(axes, vol.columns):
                ax.plot(vol.index, vol[ticker], color=theme.series[0], linewidth=1.2)
                end_label(ax, vol.index[-1], vol[ticker].iloc[-1], ticker, theme)
                ax.set_ylim(bottom=0)
            path = charts / f"01-realized-volatility-{theme.name}.png"
            charts.mkdir(parents=True, exist_ok=True)
            fig.savefig(path)
            plt.close(fig)
        paths.append(path)
    return paths
