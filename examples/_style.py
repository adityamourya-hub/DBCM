"""Shared figure style for examples (validated default categorical palette, fixed order)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # slots 1-4, never cycled
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "font.size": 9, "axes.titlesize": 10,
    "axes.titlecolor": TEXT, "legend.frameon": False, "savefig.dpi": 140, "figure.dpi": 100,
})
