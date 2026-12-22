r"""Uncertainty-aware differentiable surrogate for expensive simulations.

Used where a full solver is too expensive to call inside an optimization loop — e.g. a
molecular-dynamics property, a cure-kinetics or melt-pool simulation in a manufacturing
process. The model is a bootstrap ensemble of random-Fourier-feature ridge regressors:

* mean and *epistemic* spread from the ensemble (plus a residual noise estimate),
* analytic input gradients (so it can sit inside gradient-based optimizers),
* an explicit **domain-of-validity** check (normalized nearest-neighbour distance to the
  training set). Optimizing a surrogate outside its training domain is the most common
  way surrogate-driven design fails; the verification layer turns this into a hard flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class RFFEnsembleSurrogate:
    n_features: int = 256
    n_members: int = 8
    lengthscale: float = 0.5
    ridge: float = 1e-3
    seed: int = 0

    def fit(self, X: Array, y: Array) -> RFFEnsembleSurrogate:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y must have the same number of rows.")
        if X.shape[0] < 4:
            raise ValueError("At least 4 training samples are required.")
        rng = np.random.default_rng(self.seed)
        self.x_mean = X.mean(axis=0)
        self.x_std = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) if y.std() > 0 else 1.0
        Xs = (X - self.x_mean) / self.x_std
        ys = (y - self.y_mean) / self.y_std
        d = X.shape[1]
        self.W = rng.standard_normal((self.n_members, d, self.n_features)) / self.lengthscale
        self.b = rng.uniform(0, 2 * np.pi, (self.n_members, self.n_features))
        self.w = np.zeros((self.n_members, self.n_features))
        resid = []
        for m in range(self.n_members):
            idx = rng.integers(0, X.shape[0], X.shape[0])
            Phi = self._features(Xs[idx], m)
            A = Phi.T @ Phi + self.ridge * np.eye(self.n_features)
            self.w[m] = np.linalg.solve(A, Phi.T @ ys[idx])
            resid.append(ys - self._features(Xs, m) @ self.w[m])
        self.noise_std = float(np.std(np.mean(resid, axis=0))) * self.y_std
        # domain radius from nearest-neighbour spacing of the *distinct* design points
        # (replicates at the same input would otherwise collapse it to zero)
        self.X_train_s = np.unique(Xs, axis=0)
        if self.X_train_s.shape[0] >= 2:
            nn = self._nn_dist(self.X_train_s, exclude_self=True)
            self.domain_radius = max(float(np.quantile(nn, 0.95) * 2.0), 1e-6)
        else:
            self.domain_radius = 1.0
        return self

    def _features(self, Xs: Array, m: int) -> Array:
        return np.sqrt(2.0 / self.n_features) * np.cos(Xs @ self.W[m] + self.b[m])

    def _nn_dist(self, Xs: Array, exclude_self: bool = False) -> Array:
        d2 = ((Xs[:, None, :] - self.X_train_s[None, :, :]) ** 2).sum(-1) if hasattr(self, "X_train_s") \
            else ((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)
        if exclude_self:
            d2 = d2 + np.where(np.eye(d2.shape[0], d2.shape[1]) > 0, np.inf, 0.0)
        return np.sqrt(d2.min(axis=1))

    def predict(self, X: Array) -> tuple[Array, Array]:
        Xs = (np.atleast_2d(np.asarray(X, dtype=float)) - self.x_mean) / self.x_std
        preds = np.stack([self._features(Xs, m) @ self.w[m] for m in range(self.n_members)])
        preds = preds * self.y_std + self.y_mean
        mean = preds.mean(axis=0)
        std = np.sqrt(preds.var(axis=0) + self.noise_std**2)
        return mean, std

    def gradient(self, x: Array) -> tuple[float, Array, float, Array]:
        """Mean, d mean/dx, std, d std/dx (epistemic part) at a single point."""
        x = np.asarray(x, dtype=float).ravel()
        xs = (x - self.x_mean) / self.x_std
        scale = np.sqrt(2.0 / self.n_features)
        vals, grads = [], []
        for m in range(self.n_members):
            arg = xs @ self.W[m] + self.b[m]
            vals.append(scale * np.cos(arg) @ self.w[m])
            grads.append(-(self.W[m] * (scale * np.sin(arg) * self.w[m])).sum(axis=1))
        v = np.array(vals) * self.y_std + self.y_mean
        g = np.array(grads) * self.y_std / self.x_std
        mean = float(v.mean())
        dmean = g.mean(axis=0)
        var_e = float(v.var())
        std = float(np.sqrt(var_e + self.noise_std**2))
        dvar = 2.0 * ((v - mean)[:, None] * (g - dmean)).mean(axis=0)
        return mean, dmean, std, dvar / (2.0 * std)

    def in_domain(self, X: Array) -> tuple[NDArray[np.bool_], Array]:
        Xs = (np.atleast_2d(np.asarray(X, dtype=float)) - self.x_mean) / self.x_std
        dist = self._nn_dist(Xs)
        return dist <= self.domain_radius, dist / self.domain_radius

    def save(self, path: str | Path) -> None:
        np.savez(path, W=self.W, b=self.b, w=self.w, x_mean=self.x_mean, x_std=self.x_std,
                 y=np.array([self.y_mean, self.y_std, self.noise_std, self.domain_radius]),
                 X_train_s=self.X_train_s,
                 cfg=np.array([self.n_features, self.n_members, self.lengthscale, self.ridge, self.seed]))

    @classmethod
    def load(cls, path: str | Path) -> RFFEnsembleSurrogate:
        d = np.load(path)
        cfg = d["cfg"]
        obj = cls(int(cfg[0]), int(cfg[1]), float(cfg[2]), float(cfg[3]), int(cfg[4]))
        obj.W, obj.b, obj.w = d["W"], d["b"], d["w"]
        obj.x_mean, obj.x_std, obj.X_train_s = d["x_mean"], d["x_std"], d["X_train_s"]
        obj.y_mean, obj.y_std, obj.noise_std, obj.domain_radius = (float(v) for v in d["y"])
        return obj
