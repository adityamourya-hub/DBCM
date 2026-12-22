"""Compare constraint-enforcement strategies on the classic MBB beam (60×20, V=0.5)."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _style import SERIES, TEXT2, plt

from dbcm.design import DensityField
from dbcm.optim import AugmentedLagrangian, OptimalityCriteria, ProjectedGradient
from dbcm.physics import (
    EdgeSelector,
    IsotropicMaterial,
    LinearElasticitySolver,
    PointSelector,
    StructuredGrid,
)
from dbcm.problems import ElasticityDesignProblem

g = StructuredGrid(60, 20)
supports = [(EdgeSelector("left"), ("x",)), (PointSelector(60, 0), ("y",))]   # symmetry + roller
solver = LinearElasticitySolver(g, IsotropicMaterial(), supports, [[(PointSelector(0, 20), 0.0, -1.0)]])
field = DensityField(g, filter_radius=2.4)
problem = ElasticityDesignProblem(solver, field, 0.5)
x0 = field.initial(0.5)

runs = {}
for name, opt in [("Optimality criteria", OptimalityCriteria(max_iter=150)),
                  ("Spectral projected gradient", ProjectedGradient(max_iter=150)),
                  ("Augmented Lagrangian", AugmentedLagrangian(max_outer=8))]:
    t = time.perf_counter()
    r = opt.run(problem, x0)
    runs[name] = (r, time.perf_counter() - t)
    print(f"{name:<28} compliance={r.f * problem.c_ref:8.3f}  evals={r.n_evals:4d}  "
          f"volume={field.volume_fraction(r.x):.4f}  {r.message}")

fig = plt.figure(figsize=(10, 5.2))
ax = fig.add_subplot(2, 1, 1)
for (name, (r, _)), c in zip(runs.items(), SERIES, strict=False):
    evals = np.arange(1, len(r.history) + 1)
    if r.method == "augmented_lagrangian":
        evals = np.cumsum([h["inner_iters"] + 1 for h in r.history])
    ax.plot(evals, [h["f"] * problem.c_ref for h in r.history], color=c, label=name)
ax.set_yscale("log")
ax.set_xlabel("physics solves (approx.)")
ax.set_ylabel("compliance")
ax.legend(fontsize=8)
ax.set_title("Convergence — every iterate of OC and SPG satisfies the volume constraint exactly")
for i, (name, (r, sec)) in enumerate(runs.items()):
    a = fig.add_subplot(2, 3, 4 + i)
    a.imshow(1 - g.elem_grid(field.forward(r.x)), cmap="gray", vmin=0, vmax=1)
    a.set_title(f"{name}\nc = {r.f * problem.c_ref:.2f}  ({sec:.1f}s)", fontsize=8, color=TEXT2)
    a.axis("off")
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "images" / "optimizer_comparison.png"
fig.savefig(out)
print("figure →", out)
