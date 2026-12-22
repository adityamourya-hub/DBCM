"""Dirac brackets where they genuinely apply.

1. Reproduces the original notebook (constraint matrix C, bracket values).
2. Shows a case where the Dirac correction is non-zero.
3. Shows that first-class constraints are detected and refused.
4. Integrates a constrained pendulum with the Dirac flow and cross-checks it against an
   independent RATTLE integrator and the reduced (θ) equation of motion.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _style import SERIES, plt

from dbcm.core import ConstraintSet, DiracIntegrator, NotSecondClassError, PhaseSpace, dirac_tensor
from dbcm.physics import Pendulum2D, rattle_integrate

ps = PhaseSpace(2)
cs = ConstraintSet.from_functions([lambda z: z[0], lambda z: z[2]], names=["q1", "p1"])
z = np.array([0.0, 1.1, 0.0, -0.3])
print("classification:", ps.classify(z, cs).explain())

f = lambda z: z[0] * z[1] + z[1] ** 2 + 0.3 * z[3] + z[2] * z[3]  # noqa: E731
g = lambda z: z[1] * z[3] - z[0] ** 2 + z[0] * z[3]  # noqa: E731
print(f"Poisson {{f,g}}  = {ps.poisson(f, g, z):.6f}")
print(f"Dirac   {{f,g}}* = {ps.dirac(f, g, z, cs):.6f}   (correction {ps.dirac_correction(f, g, z, cs):+.6f})")

first_class = ConstraintSet.from_functions([lambda z: z[0], lambda z: z[1]])
try:
    dirac_tensor(first_class.jacobian(z), ps.J)
except NotSecondClassError as e:
    print("refused as expected:", str(e)[:90], "...")

p = Pendulum2D()
z0 = p.state_from_angle(1.2, 0.0)
dt, n = 5e-3, 1200
dirac = DiracIntegrator(p.system()).integrate(z0, dt, n)
rattle = rattle_integrate(p, z0, dt, n)
ref = p.reduced_reference(1.2, 0.0, dt, n)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].semilogy(dirac.t, np.abs(Pendulum2D.angle(dirac.z) - ref) + 1e-16, color=SERIES[0],
               label="Dirac flow (RK4 + retraction)")
ax[0].semilogy(rattle.t, np.abs(Pendulum2D.angle(rattle.z) - ref) + 1e-16, color=SERIES[1], label="RATTLE reference")
ax[0].set_title("Angle error vs. reduced θ-dynamics")
ax[0].set_xlabel("time [s]")
ax[0].legend(fontsize=8)
ax[1].semilogy(dirac.t, dirac.constraint_violation + 1e-17, color=SERIES[0], label="Dirac flow")
ax[1].semilogy(rattle.t, rattle.constraint_violation + 1e-17, color=SERIES[1], label="RATTLE")
ax[1].set_title("Max |Φ(z)| along the trajectory")
ax[1].set_xlabel("time [s]")
ax[1].legend(fontsize=8)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "images" / "dirac_pendulum.png"
fig.savefig(out)
print(f"energy drift: Dirac {dirac.relative_energy_drift:.2e}, RATTLE {rattle.relative_energy_drift:.2e}")
print("figure →", out)
