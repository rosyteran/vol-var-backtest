"""Chart theme: one palette, stepped separately for light and dark backgrounds.

Categorical slots 1-3 (blue, orange, aqua) pass colorblind-separation checks
in both modes. The light-mode orange and aqua sit below 3:1 contrast on white,
so every chart also gets direct labels and a CSV table in data/processed/.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    axis: str
    series: tuple[str, str, str]
    diverging_neg: str
    diverging_pos: str


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    text="#191919",
    text_secondary="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    series=("#257de0", "#f47230", "#00b894"),
    diverging_neg="#257de0",
    diverging_pos="#ec4647",
)

DARK = Theme(
    name="dark",
    surface="#191919",
    text="#efefef",
    text_secondary="#9c9c9c",
    grid="#303030",
    axis="#474747",
    series=("#338ced", "#e76624", "#00a888"),
    diverging_neg="#338ced",
    diverging_pos="#eb6263",
)

THEMES = (LIGHT, DARK)

FONT = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


@contextmanager
def themed(theme: Theme):
    rc = {
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "font.family": "sans-serif",
        "font.sans-serif": FONT,
        "font.size": 11,
        "text.color": theme.text,
        "axes.labelcolor": theme.text_secondary,
        "axes.edgecolor": theme.axis,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": theme.grid,
        "grid.linewidth": 1,
        "grid.linestyle": "-",
        "xtick.color": theme.text_secondary,
        "ytick.color": theme.text_secondary,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.minor.size": 0,
        "xtick.minor.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": theme.text_secondary,
    }
    with mpl.rc_context(rc):
        yield


def new_figure(title: str, subtitle: str, source: str, theme: Theme):
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=100)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.76, bottom=0.14)
    fig.text(0.08, 0.93, title, fontsize=16, fontweight="bold", color=theme.text)
    fig.text(0.08, 0.875, subtitle, fontsize=11, color=theme.text_secondary)
    fig.text(0.08, 0.03, f"Source: {source}", fontsize=9, color=theme.text_secondary)
    return fig, ax


def end_label(ax, x, y, text: str, theme: Theme, dy: float = 0, **kwargs) -> None:
    """Direct label at the end of a line, in text ink (never the series color)."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(8, dy),
        textcoords="offset points",
        va="center",
        fontsize=10,
        color=theme.text,
        annotation_clip=False,
        **kwargs,
    )


def end_dot(ax, x, y, color: str, theme: Theme) -> None:
    ax.scatter([x], [y], s=64, color=color, edgecolors=theme.surface, linewidths=2, zorder=5)
