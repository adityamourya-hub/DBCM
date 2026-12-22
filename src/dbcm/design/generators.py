"""Generative priors that propose diverse starting designs.

Topology optimization is non-convex: different starting points converge to different,
often comparably good, local optima. Generators exploit this to return a *portfolio* of
constraint-satisfying candidates instead of a single answer.

* :class:`UniformGenerator`      — the classical baseline (constant density)
* :class:`RandomFieldGenerator`  — smooth Gaussian random fields (no training data needed)
* :class:`PCAGenerator`          — a learned linear-Gaussian prior (probabilistic PCA)
  fitted on a library of previously optimized designs; supports encode/decode and
  latent sampling with a temperature. Neural priors (VAE, diffusion) plug into the same
  ``Generator`` protocol.

Every proposal is *refined* by a physics-coupled optimizer afterwards; generators never
bypass constraint enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from dbcm.physics.mesh import StructuredGrid

Array = NDArray[np.float64]


class Generator(Protocol):
    name: str

    def sample(self, n: int, rng: np.random.Generator) -> Array: ...


def _match_mean(x: Array, target: float, lo: float = 0.01, hi: float = 1.0) -> Array:
    """Shift a field so that mean(clip(x + s)) = target (bisection on the shift s)."""
    a, b = -2.0, 2.0
    for _ in range(60):
        s = 0.5 * (a + b)
        if np.mean(np.clip(x + s, lo, hi)) > target:
            b = s
        else:
            a = s
    return np.clip(x + 0.5 * (a + b), lo, hi)


@dataclass
class UniformGenerator:
    grid: StructuredGrid
    volfrac: float
    name: str = "uniform"

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        return np.full((n, self.grid.n_elem), self.volfrac)


@dataclass
class RandomFieldGenerator:
    grid: StructuredGrid
    volfrac: float
    length_scale: float = 4.0     # in elements
    amplitude: float = 0.35
    name: str = "random_field"

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        out = np.empty((n, self.grid.n_elem))
        for k in range(n):
            if k == 0:
                out[k] = self.volfrac        # always include the classical baseline
                continue
            noise = rng.standard_normal((self.grid.nelx, self.grid.nely))
            f = gaussian_filter(noise, self.length_scale, mode="reflect")
            f = f / (f.std() + 1e-12) * self.amplitude
            out[k] = _match_mean(self.volfrac + f.ravel(), self.volfrac)
        return out


@dataclass
class PCAGenerator:
    n_components: int = 8
    temperature: float = 1.0
    name: str = "pca"

    def fit(self, designs: Array) -> PCAGenerator:
        X = np.asarray(designs, dtype=float)
        if X.shape[0] < 2:
            raise ValueError("Need at least two designs to fit a PCA prior.")
        self.mean = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.components = Vt[:k]
        self.latent_std = S[:k] / np.sqrt(max(X.shape[0] - 1, 1))
        total = float(np.sum(S**2))
        self.explained_variance_ratio = (S[:k] ** 2) / total if total > 0 else np.zeros(k)
        return self

    def encode(self, x: Array) -> Array:
        return (np.atleast_2d(x) - self.mean) @ self.components.T

    def decode(self, z: Array) -> Array:
        return np.clip(self.mean + np.atleast_2d(z) @ self.components, 0.0, 1.0)

    def decode_jacobian_T(self, z: Array, dJ_dx: Array) -> Array:
        """dJ/dz for x = clip(mean + z C) (zero gradient where clipped)."""
        raw = self.mean + np.asarray(z) @ self.components
        mask = (raw > 0.0) & (raw < 1.0)
        return (dJ_dx * mask) @ self.components.T

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        z = rng.standard_normal((n, self.components.shape[0])) * self.latent_std * self.temperature
        return self.decode(z)

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, components=self.components, latent_std=self.latent_std,
                 evr=self.explained_variance_ratio, cfg=np.array([self.n_components, self.temperature]))

    @classmethod
    def load(cls, path: str | Path) -> PCAGenerator:
        d = np.load(path)
        obj = cls(int(d["cfg"][0]), float(d["cfg"][1]))
        obj.mean, obj.components, obj.latent_std = d["mean"], d["components"], d["latent_std"]
        obj.explained_variance_ratio = d["evr"]
        return obj
