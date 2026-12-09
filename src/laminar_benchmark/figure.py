# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Draw the figure of Elo and mean rank: Elo with the range of task ranks, and mean rank by scale."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .printed import printed_float  # noqa: E402
from .rebuild import Rebuilt  # noqa: E402
from .records import METHODS, SCALES  # noqa: E402

COLOR = {"Laminar": "#2f6db5", "scGPT-spatial": "#e08a2c", "TERRA-112": "#3b9b5a"}
GREY = "#8a8a8a"


def draw(r: Rebuilt, path: Path) -> Path:
    """Draw panel a (Elo with the range, interquartile range and median of the task ranks) and panel b.

    Panel b shows the mean rank over the tasks of each scale. The file is written to ``path``.

    >>> draw.__name__
    'draw'
    """
    elo = r.elo or {m: printed_float("table1", m, "Elo") for m in METHODS}
    order = sorted(METHODS, key=lambda m: -elo[m])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for i, m in enumerate(order):
        y = len(order) - 1 - i
        c = COLOR.get(m, GREY)
        x = max(elo[m], 1400)
        ax.plot([1400, x], [y, y], color=c, lw=1, alpha=0.5)
        ax.scatter([x], [y], color=c, s=40, zorder=3, marker="o" if m != "Laminar" else "D")
        if elo[m] < 1400:
            ax.annotate("", xy=(1400, y), xytext=(1430, y), arrowprops={"arrowstyle": "->", "color": c})
        ax.text(1395, y, m, ha="right", va="center", fontsize=9, color=c)
        rk = [r.ranks[t][m] for t in r.tasks if m in r.ranks[t]]
        q1, med, q3 = np.percentile(rk, [25, 50, 75])
        x0 = 1745
        sc = 4.0
        ax.plot([x0 + sc * min(rk), x0 + sc * max(rk)], [y, y], color=c, lw=1)
        ax.add_patch(plt.Rectangle((x0 + sc * q1, y - 0.25), sc * (q3 - q1), 0.5, fill=False, ec=c, lw=1))
        ax.plot([x0 + sc * med] * 2, [y - 0.25, y + 0.25], color=c, lw=2)
        ax.text(x0 + sc * 15 + 8, y, f"{elo[m]:.0f}", va="center", fontsize=8, color=c)
    ax.set_xlim(1000, 1950)
    ax.set_xticks([1400, 1500, 1600, 1700])
    ax.set_yticks([])
    ax.set_xlabel("Elo (raw counts = 1500)")
    ax.set_title("a  Elo rating, with the range of the task ranks", loc="left", fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    scales = list(SCALES)
    for m in METHODS:
        y = [r.mean_rank_scale[m][s] for s in scales]
        bx.plot(
            range(3),
            y,
            color=COLOR.get(m, "#cccccc"),
            lw=2 if m in COLOR else 1,
            zorder=3 if m in COLOR else 1,
            ls="--" if m == "scGPT-spatial" else "-",
        )
    bx.set_ylim(15, 1)
    bx.set_xticks(range(3), scales)
    bx.set_ylabel("mean rank over the tasks of a scale")
    bx.set_title("b  Mean rank by scale", loc="left", fontsize=10)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
