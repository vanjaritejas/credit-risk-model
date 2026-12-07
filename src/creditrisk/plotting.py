"""Shared chart style: thin marks, quiet axes, a fixed colour per model."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#257de0"     # logistic regression (series 1)
ORANGE = "#f47230"   # XGBoost (series 2)
AQUA = "#00b894"     # third series when needed
GRAY = "#9c9c9c"     # reference lines
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

LABEL_BOX = dict(facecolor="white", edgecolor="none", pad=1.5)

MODEL_COLORS = {"Logistic regression": BLUE, "XGBoost": ORANGE}


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
