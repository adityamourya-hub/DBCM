"""Constrained MD (Dirac flow) → uncertainty-aware surrogate → process-style optimization.

A 5-bead chain with rigid bonds (second-class constraints) is simulated with the Dirac
integrator at several initial temperatures; the time-averaged end-to-end distance is the
"property". An RFF-ensemble surrogate is fitted and queried with uncertainty and an
explicit domain-of-validity flag.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _style import SERIES, plt

from dbcm.core import DiracIntegrator
from dbcm.physics import BondConstrainedChain, RFFEnsembleSurrogate

chain = BondConstrainedChain(5)
integ = DiracIntegrator(chain.system())
temps = np.linspace(0.1, 1.5, 12)
X, y = [], []
for k, T in enumerate(temps):
    for seed in range(2):
        z0 = chain.initial_state(T, seed=10 * k + seed)
        tr = integ.integrate(z0, 4e-3, 400, record_every=20)
        X.append([T])
        y.append(np.mean([chain.end_to_end(z) for z in tr.z]))
        print(f"T={T:.2f} seed={seed}  <R_ee>={y[-1]:.3f}  max|Φ|={tr.max_violation:.1e}  "
              f"ΔE/E={tr.relative_energy_drift:.1e}")
X, y = np.array(X), np.array(y)
sur = RFFEnsembleSurrogate(lengthscale=0.6, n_members=12).fit(X, y)
grid = np.linspace(0.0, 2.2, 200)[:, None]
mean, std = sur.predict(grid)
inside, _ = sur.in_domain(grid)

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.fill_between(grid[:, 0], mean - 2 * std, mean + 2 * std, color=SERIES[0], alpha=0.18, lw=0, label="±2σ (ensemble)")
ax.plot(grid[:, 0], mean, color=SERIES[0], label="surrogate mean")
ax.scatter(X[:, 0], y, s=22, color=SERIES[1], edgecolor="white", linewidth=1.0, zorder=3, label="Dirac-flow MD samples")
ax.axvspan(grid[~inside, 0].min() if (~inside).any() else 2.2, 2.2, color="#e6e6e6", alpha=0.6, lw=0,
           label="outside validity domain")
ax.set_xlabel("initial temperature (reduced units)")
ax.set_ylabel("mean end-to-end distance")
ax.legend(fontsize=8)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "images" / "md_surrogate.png"
fig.savefig(out)
print("figure →", out)
