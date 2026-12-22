"""Weighted-sum vs. worst-case (minimax) design under three load cases."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _style import SERIES, TEXT2, plt

from dbcm.design import DensityField
from dbcm.optim import ProjectedGradient, RobustMinimax
from dbcm.physics import (
    EdgeSelector,
    IsotropicMaterial,
    LinearElasticitySolver,
    PointSelector,
    StructuredGrid,
)
from dbcm.problems import ElasticityDesignProblem

g = StructuredGrid(60, 30)
cases = ["vertical tip", "axial tip", "top-corner"]
solver = LinearElasticitySolver(g, IsotropicMaterial(), [(EdgeSelector("left"), ("x", "y"))],
                                [[(PointSelector(60, 15), 0.0, -1.0)], [(PointSelector(60, 15), 1.5, 0.0)],
                                 [(PointSelector(60, 30), 0.0, -0.6)]])
field = DensityField(g, 1.8)
pb = ElasticityDesignProblem(solver, field, 0.4)
x0 = field.initial(0.4)
ws = ProjectedGradient(max_iter=200).run(pb, x0)
mm = RobustMinimax(max_iter=240).run(pb, x0)
c_ws = pb.evaluate_scenarios(ws.x)[0] * pb.scenario_scale
c_mm = pb.evaluate_scenarios(mm.x)[0] * pb.scenario_scale
print("weighted-sum per case:", np.round(c_ws, 2), "worst", c_ws.max().round(2))
print("minimax      per case:", np.round(c_mm, 2), "worst", c_mm.max().round(2))
print("scenario weights at optimum:", np.round(mm.extras["scenario_weights"], 3))

fig = plt.figure(figsize=(10, 3.4))
for i, (title, x) in enumerate([("Weighted sum", ws.x), ("Worst case (minimax)", mm.x)]):
    a = fig.add_subplot(1, 3, i + 1)
    a.imshow(1 - g.elem_grid(field.forward(x)), cmap="gray", vmin=0, vmax=1)
    a.set_title(title, fontsize=9, color=TEXT2)
    a.axis("off")
ax = fig.add_subplot(1, 3, 3)
idx = np.arange(3)
ax.bar(idx - 0.2, c_ws, 0.38, color=SERIES[0], label="weighted sum")
ax.bar(idx + 0.2, c_mm, 0.38, color=SERIES[1], label="minimax")
ax.set_xticks(idx, cases, fontsize=8)
ax.set_ylabel("compliance")
ax.set_title("Per-load-case compliance (lower is better)")
ax.legend(fontsize=8)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "images" / "robust_minimax.png"
fig.savefig(out)
print("figure →", out)
