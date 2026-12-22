"""Charts for the backtest notebook and README."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"blend": "#257de0", "market": "#f47230", "elo": "#00b894", "naive": "#8a8a8a"}
LABELS = {"market": "Market only", "blend": "Blend (the model)", "elo": "Elo only", "naive": "Naive baseline"}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 160,
}


def _title(fig: Figure, title: str, subtitle: str) -> None:
    height = fig.get_size_inches()[1]
    fig.text(0.02, 1 - 0.18 / height, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.50 / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def metric_comparison(panels: Sequence[Mapping], subtitle: str) -> Figure:
    """One dot-and-interval panel per metric.

    Each panel: {"title", "percent", "values": {predictor: (mean, low, high)}}.
    """
    order = ["market", "blend", "elo", "naive"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.9), sharey=True)
        for ax, panel in zip(axes, panels):
            for y, name in enumerate(order):
                mean, low, high = panel["values"][name]
                ax.plot([low, high], [y, y], color=COLORS[name], lw=2, solid_capstyle="round")
                ax.plot(mean, y, "o", ms=9, color=COLORS[name], mec="white", mew=1.5)
                text = f"{mean:.1%}" if panel.get("percent") else f"{mean:.3f}"
                ax.annotate(text, (mean, y), xytext=(0, 9), textcoords="offset points", ha="center")
            ax.set_title(panel["title"], loc="left", fontsize=11, color=INK)
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            if panel.get("percent"):
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0].set_yticks(range(len(order)), [LABELS[n] for n in order], color=INK)
        axes[0].set_ylim(len(order) - 0.5, -0.6)
        _title(fig, "The betting market forecast match results better than the model", subtitle)
        fig.subplots_adjust(left=0.15, right=0.98, top=0.70, bottom=0.10, wspace=0.12)
    return fig


def calibration(tables: Mapping[str, Sequence[Mapping]], subtitle: str) -> Figure:
    """Predicted probability against observed frequency, one panel per predictor."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(tables), figsize=(11, 4.7), sharey=True)
        for ax, (name, rows) in zip(axes, tables.items()):
            x = np.array([r["mean_predicted"] for r in rows])
            y = np.array([r["observed_rate"] for r in rows])
            ax.plot([0, 1], [0, 1], color=AXIS, lw=1.2)
            ax.vlines(x, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows],
                      color=COLORS[name], lw=2, alpha=0.45)
            ax.plot(x, y, "o", ms=9, color=COLORS[name], mec="white", mew=1.5)
            for r in rows:
                ax.annotate(f"{r['n']}", (r["mean_predicted"], -0.10), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=9, color=MUTED)
            ax.set_title(LABELS[name], loc="left", fontsize=11, color=INK)
            ax.set(xlim=(0, 1), ylim=(-0.10, 1.0), xlabel="Predicted probability", aspect="equal",
                   xticks=np.arange(0, 1, 0.2), yticks=np.arange(0, 1.01, 0.2))
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0].set_ylabel("How often it happened")
        _title(fig, "Elo alone was overconfident; the market and the blend were closer to the line", subtitle)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.12, wspace=0.10)
    return fig


def cumulative_roi(bets: pd.DataFrame, title: str, subtitle: str, min_bets: int = 10) -> Figure:
    """Running ROI over the tournament for all bets, 1X2 and totals."""
    series = {
        "All bets": (bets, INK, 2.4),
        "1X2": (bets[bets["market"] == "h2h"], "#6a4ce2", 2),
        "Over/under 2.5": (bets[bets["market"] == "totals"], "#ee7fac", 2),
    }
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.axhline(0, color=AXIS, lw=1.2)
        for label, (table, color, width) in series.items():
            by_day = table.groupby(pd.to_datetime(table["kickoff_utc"]).dt.date)["profit"].agg(["sum", "size"])
            total = by_day.cumsum()
            running = (total["sum"] / total["size"])[total["size"] >= min_bets]
            ax.plot(running.index, running, color=color, lw=width)
            ax.plot(running.index[-1], running.iloc[-1], "o", ms=8, color=color, mec="white", mew=1.5, clip_on=False)
            ax.annotate(f"{label}: {running.iloc[-1]:+.1%}\n{len(table)} bets", (running.index[-1], running.iloc[-1]),
                        xytext=(10, 0), textcoords="offset points", va="center")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(mdates.SU))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_xlim(right=pd.to_datetime(bets["kickoff_utc"]).dt.date.max())
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("ROI so far")
        _title(fig, title, subtitle)
        fig.subplots_adjust(left=0.08, right=0.83, top=0.82, bottom=0.09)
    return fig
