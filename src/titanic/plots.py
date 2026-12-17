"""Shared matplotlib style for the notebooks."""

import matplotlib.pyplot as plt

SURVIVED = "#257de0"
DIED = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def set_style():
    """Quiet axes, light grid, one font family for every chart."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    })


def rate_bars(ax, rates, counts=None, color=SURVIVED, title=None):
    """Horizontal-free bar chart of survival rates with value labels.

    Args:
        ax: matplotlib axes.
        rates: Series of survival rates indexed by category.
        counts: optional Series of group sizes shown under each label.
        color: bar color.
        title: axes title.
    """
    labels = [f"{k}\n(n={counts[k]})" if counts is not None else str(k)
              for k in rates.index]
    bars = ax.bar(labels, rates.values, color=color, width=0.6)
    for b, v in zip(bars, rates.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}",
                ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    if title:
        ax.set_title(title)
    return ax
