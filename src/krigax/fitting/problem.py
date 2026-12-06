# -*- coding: utf-8 -*-
"""Unified context for variogram fitting problems (generic, decoupled from any dataset).

In the paper, ``Problem.build(field)`` directly consumed the project-specific ``data.Field``; here it is replaced by
three entry points: regular gridded fields, arbitrary point clouds, and explicit arrays. All entry points produce the same
``(gamma_emp, weights, dxy, X, z)`` structure, so the fitter is independent of the data source.

The evaluation set ``(X_eval, z_eval)`` and the calibration set ``(X, z)`` are **strictly disjoint**;
absolute leave-one-out cross-validation values cannot be compared across different point sets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import jax.numpy as jnp

from ..variogram import empirical as emp
from ..splits import grid_split, random_split

__all__ = ["VariogramProblem", "precompute_nbr_idx"]


def precompute_nbr_idx(X, k: int = 24):
    """Precompute leave-one-out neighbor indices (the ``jnp.argsort`` path must be reused to remain bit-for-bit identical to the loss)."""
    Xj = jnp.asarray(X)
    n = Xj.shape[0]
    k = int(min(k, n - 1))
    D = Xj[:, None, :] - Xj[None, :, :]
    d2 = jnp.sum(D * D, axis=-1) + jnp.eye(n) * 1e18
    return np.asarray(jnp.argsort(d2, axis=1)[:, :k])


@dataclass
class VariogramProblem:
    """Fixed empirical quantities: variogram, weights, lag vectors, leave-one-out points and independent evaluation points."""

    gamma_emp: jnp.ndarray
    weights: jnp.ndarray
    dxy: jnp.ndarray
    X: jnp.ndarray
    z: jnp.ndarray
    X_eval: object = None
    z_eval: object = None
    k_nbr: int = 24
    nbr_idx: object = None
    cell: float = 1.0
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- Construction
    @classmethod
    def from_grid(cls, z, cell: float = 1.0, n_loocv: int = 600,
                  k_nbr: int = 24, hmax_frac: float = 0.5, seed: int = 0,
                  weight_power: float = 1.0, weight_scheme: str = "n",
                  n_eval: int | None = None, precompute_nbr: bool = False,
                  mask=None, signed: bool = False, radius: int | None = None):
        """Construct from a 2D regular gridded field.

        ``signed=False`` uses the FFT half-variogram (consistent with the original paper's training loss);
        ``signed=True`` uses the full signed lag variogram (required for directional anisotropy analysis).
        """
        zg = np.asarray(z, dtype=np.float64)
        ny, nx = zg.shape
        if signed:
            gamma, n, dxy = emp.signed_variogram_map(
                zg, cell=cell, radius=radius, mask=mask)
            w = emp.weights_from_counts(n, dxy, hmax_frac=hmax_frac,
                                        power=weight_power,
                                        scheme=weight_scheme, gamma=gamma)
        else:
            if mask is not None:
                gamma, n = emp.variogram_map_masked(zg, mask)
            else:
                gamma, n = emp.variogram_map(zg)
            dxy, _ = emp.lag_vectors(ny, nx, cell)
            w = emp.loss_weights(n, dxy, cell, hmax_frac=hmax_frac,
                                 power=weight_power, scheme=weight_scheme,
                                 gamma=gamma)
        w = w / max(float(w.sum()), 1e-30)

        rng = np.random.default_rng(seed)
        flat = rng.choice(ny * nx, size=min(n_loocv, ny * nx), replace=False)
        ii, jj = np.unravel_index(flat, (ny, nx))
        X = np.column_stack([jj * cell, ii * cell])
        zz = zg[ii, jj]
        Xev = zev = None
        if n_eval:
            rest = np.setdiff1d(np.arange(ny * nx), flat)
            ef = rng.choice(rest, size=min(n_eval, rest.size), replace=False)
            ei, ej = np.unravel_index(ef, (ny, nx))
            Xev = np.column_stack([ej * cell, ei * cell])
            zev = zg[ei, ej]
        return cls(gamma_emp=jnp.asarray(gamma), weights=jnp.asarray(w),
                   dxy=jnp.asarray(dxy), X=jnp.asarray(X), z=jnp.asarray(zz),
                   X_eval=None if Xev is None else jnp.asarray(Xev),
                   z_eval=None if zev is None else jnp.asarray(zev),
                   k_nbr=k_nbr,
                   nbr_idx=precompute_nbr_idx(X, k_nbr) if precompute_nbr else None,
                   cell=float(cell),
                   meta=dict(ny=ny, nx=nx, n_lags=int(np.count_nonzero(w)),
                             signed=signed, weight_scheme=weight_scheme,
                             origin="grid", seed=seed))

    @classmethod
    def from_points(cls, coords, values, cell: float = 1.0,
                    radius: int | None = None, n_loocv: int | None = 600,
                    k_nbr: int = 24, hmax_frac: float = 0.5, seed: int = 0,
                    weight_scheme: str = "n", eval_frac: float = 0.25,
                    precompute_nbr: bool = False):
        """Construct from an arbitrary 2D point cloud (full signed lag variogram)."""
        X = np.asarray(coords, dtype=np.float64)
        z = np.asarray(values, dtype=np.float64).ravel()
        gamma, n, dxy = emp.signed_variogram_map(
            coords=X, values=z, cell=cell, radius=radius)
        w = emp.weights_from_counts(n, dxy, hmax_frac=hmax_frac,
                                    scheme=weight_scheme, gamma=gamma)
        w = w / max(float(w.sum()), 1e-30)
        # Perform the disjoint split first, then sample leave-one-out points **only from the training part**: if X is sampled from the full point set,
        # calibration points will intersect X_eval, making the leave-one-out report incomparable with the independent accuracy assessment.
        Xtr, ztr, Xev, zev = random_split(X, z, frac=eval_frac, seed=seed)
        rng = np.random.default_rng(seed)
        if n_loocv is not None and n_loocv < len(Xtr):
            sel = rng.choice(len(Xtr), size=n_loocv, replace=False)
        else:
            sel = np.arange(len(Xtr))
        return cls(gamma_emp=jnp.asarray(gamma), weights=jnp.asarray(w),
                   dxy=jnp.asarray(dxy), X=jnp.asarray(Xtr[sel]),
                   z=jnp.asarray(ztr[sel]),
                   X_eval=jnp.asarray(Xev), z_eval=jnp.asarray(zev),
                   k_nbr=k_nbr,
                   nbr_idx=precompute_nbr_idx(Xtr[sel], k_nbr)
                   if precompute_nbr else None,
                   cell=float(cell),
                   meta=dict(n_points=len(z), n_lags=int(np.count_nonzero(w)),
                             signed=True, origin="points", seed=seed,
                             n_loocv=int(len(sel))))

    @classmethod
    def from_arrays(cls, gamma_emp, weights, dxy, X, z,
                    X_eval=None, z_eval=None, k_nbr: int = 24,
                    cell: float = 1.0, precompute_nbr: bool = False,
                    normalize: bool = True):
        """Construct from explicit arrays; for direct injection in reproduction experiments that already have an empirical variogram."""
        g = np.asarray(gamma_emp, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        if normalize:
            w = w / max(float(w.sum()), 1e-30)
        Xa = np.asarray(X, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64).ravel()
        return cls(gamma_emp=jnp.asarray(g), weights=jnp.asarray(w),
                   dxy=jnp.asarray(np.asarray(dxy, dtype=np.float64)),
                   X=jnp.asarray(Xa), z=jnp.asarray(za),
                   X_eval=None if X_eval is None else jnp.asarray(X_eval),
                   z_eval=None if z_eval is None else jnp.asarray(z_eval),
                   k_nbr=k_nbr,
                   nbr_idx=precompute_nbr_idx(Xa, k_nbr)
                   if precompute_nbr else None,
                   cell=float(cell),
                   meta=dict(n_lags=int(np.count_nonzero(w)), origin="arrays"))

    # ---------------------------------------------------------------- Utilities
    @property
    def ess_w(self) -> float:
        """Effective sample size of the weights (the n in AIC/BIC)."""
        w = np.asarray(self.weights, dtype=np.float64).ravel()
        s = w.sum()
        return float(s ** 2 / max(np.sum(w * w), 1e-30))

    def disjoint_splits(self, n_splits: int = 1, seed: int = 11):
        """Return several disjoint splits ``[(Xtr, ztr, Xev, zev), ...]``."""
        from ..splits import random_split
        return [random_split(np.asarray(self.X), np.asarray(self.z),
                             frac=0.25, seed=seed + s)
                for s in range(n_splits)]

    def describe(self):
        d = dict(self.meta)
        d.update(shape=list(np.asarray(self.gamma_emp).shape),
                 cell=self.cell,
                 n_lags=int(np.count_nonzero(np.asarray(self.weights))),
                 n_loocv=len(np.asarray(self.z)), k_nbr=self.k_nbr,
                 ess_w=round(self.ess_w, 2))
        return d
