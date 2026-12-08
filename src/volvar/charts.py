"""Chart 01: rolling realized volatility, one panel per asset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows, also under tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volvar.data import TICKERS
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


def forecast_chart(rv: pd.DataFrame, forecasts: pd.DataFrame, model: str, retrieved: str, charts: Path) -> list[Path]:
    """Chart 02: one model's 1-day forecast against daily realized volatility, 2019-2021."""
    f = forecasts[forecasts["model"] == model].pivot(index="date", columns="ticker", values="forecast")
    f.index = pd.to_datetime(f.index)
    window = slice("2019-01-01", "2021-12-31")
    realized = (100 * np.sqrt(252 * rv)).loc[window]
    predicted = (100 * np.sqrt(252 * f)).loc[window]
    label = {"ewma": "EWMA", "rolling": "Rolling"}[model]
    paths = []
    for theme in THEMES:
        with themed(theme):
            fig, axes = plt.subplots(len(rv.columns), 1, sharex=True, figsize=(10, 8), dpi=100)
            fig.subplots_adjust(left=0.08, right=0.86, top=0.82, bottom=0.07, hspace=0.25)
            fig.text(0.08, 0.95, "EWMA rises after volatility spikes, then decays slowly", fontsize=16, fontweight="bold", color=theme.text)
            subtitle = f"Daily realized volatility and 1-day {label} forecast, annualized %, data retrieved {retrieved}"
            fig.text(0.08, 0.91, subtitle, fontsize=11, color=theme.text_secondary)
            fig.text(0.08, 0.015, f"Source: {SOURCE}", fontsize=9, color=theme.text_secondary)
            for ax, ticker in zip(axes, rv.columns):
                (real,) = ax.plot(realized.index, realized[ticker], color=theme.text_secondary, linewidth=0.6)
                (fc,) = ax.plot(predicted.index, predicted[ticker], color=theme.series[0], linewidth=1.4)
                end_label(ax, predicted.index[-1], predicted[ticker].iloc[-1], ticker, theme)
                ax.set_ylim(bottom=0)
                if ticker == rv.columns[0]:
                    fig.legend([real, fc], ["Realized (daily)", f"{label} forecast"], loc="upper left",
                               bbox_to_anchor=(0.07, 0.895), ncol=2, fontsize=10)
            path = charts / f"02-forecast-vs-realized-{theme.name}.png"
            charts.mkdir(parents=True, exist_ok=True)
            fig.savefig(path)
            plt.close(fig)
        paths.append(path)
    return paths


def qlike_chart(losses: pd.DataFrame, dm: pd.DataFrame, retrieved: str, charts: Path) -> list[Path]:
    """Chart 03: mean QLIKE of each model relative to EWMA, per asset, full period."""
    full = losses[losses["period"] == "full"].pivot(index="ticker", columns="model", values="qlike")
    models = ["rolling", "garch", "har"]
    rel = 100 * (full[models].div(full["ewma"], axis=0) - 1)
    rel = rel.loc[[t for t in TICKERS if t in rel.index]]
    sig = {(r.ticker, r.model) for r in dm.itertuples() if r.p_holm < 0.05}
    names = {"rolling": "Rolling", "garch": "GARCH", "har": "HAR"}
    width = 0.26
    paths = []
    for theme in THEMES:
        with themed(theme):
            fig, ax = plt.subplots(figsize=(10, 5.6), dpi=100)
            fig.subplots_adjust(left=0.08, right=0.96, top=0.74, bottom=0.17)
            fig.text(0.08, 0.93, "Against EWMA, the other models' QLIKE differs by asset", fontsize=16, fontweight="bold", color=theme.text)
            subtitle = "Below zero: lower QLIKE than EWMA. Holm-corrected p-values in results/diebold_mariano.csv"
            fig.text(0.08, 0.875, subtitle, fontsize=11, color=theme.text_secondary)
            fig.text(0.08, 0.075, "* Holm-corrected p < 0.05 against EWMA (QLIKE, full period)", fontsize=9, color=theme.text_secondary)
            fig.text(0.08, 0.03, f"Source: {SOURCE}, retrieved {retrieved}", fontsize=9, color=theme.text_secondary)
            bars = []
            for i, m in enumerate(models):
                x = np.arange(len(rel)) + (i - 1) * width
                b = ax.bar(x, rel[m], width * 0.92, color=theme.series[i], zorder=3)
                bars.append(b)
                for xi, ticker, v in zip(x, rel.index, rel[m]):
                    label = f"{v:+.1f}" + ("*" if (ticker, m) in sig else "")
                    ax.annotate(label, (xi, v), xytext=(0, 4 if v >= 0 else -4), textcoords="offset points",
                                ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=theme.text)
            ax.axhline(0, color=theme.text_secondary, linewidth=1, zorder=4)
            ax.set_xticks(np.arange(len(rel)), list(rel.index))
            ax.margins(y=0.12)
            ax.set_ylabel("% difference in mean QLIKE vs EWMA")
            fig.legend(bars, [names[m] for m in models], loc="upper left", bbox_to_anchor=(0.07, 0.855), ncol=3, fontsize=10)
            path = charts / f"03-qlike-vs-ewma-{theme.name}.png"
            charts.mkdir(parents=True, exist_ok=True)
            fig.savefig(path)
            plt.close(fig)
        paths.append(path)
    return paths
