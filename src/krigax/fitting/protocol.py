# -*- coding: utf-8 -*-
"""Fitting-problem context for the paper reproduction protocol (``Problem``).

The general entry point is :class:`krigax.fitting.VariogramProblem`: ``from_grid`` /
``from_points`` / ``from_arrays(gamma_emp, weights, ...)``, decoupled from data conventions.

This module retains the ``Problem`` entry point used by the paper's experiment scripts — ``from_arrays(z, cell,
...)`` / ``from_mask(z, cell, mask, ...)`` / ``build(field)`` — whose internals
all call ``krigax``'s empirical variogram, weight and neighbor-index implementations, with numerical conventions
bit-for-bit identical to the archived
results. The reproduction package can therefore depend only on ``krigax``, without shipping a
separate fitting implementation.

New code should use :class:`VariogramProblem`; do not mix the two classes.

Note (independence of evaluation points)
--------------------
``X_ev`` is disjoint from the calibration set during interpolation, but ``gamma_emp`` is estimated from the **entire field** ``z``,
so observations at held-out points still enter the fitting objective through this empirical variogram. The truly clean protocol is
``from_mask``: the variogram is estimated only from the sampled points inside the mask.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import jax.numpy as jnp

from ..variogram import empirical as vg
from .problem import precompute_nbr_idx

__all__ = ["Problem"]


@dataclass
class Problem:
    """Fixed quantities: empirical variogram, weights, LOOCV sample points."""

    gamma_emp: jnp.ndarray        # (Ny,Nx)
    weights: jnp.ndarray          # (Ny,Nx) after normalization
    dxy: jnp.ndarray              # (Ny,Nx,2)
    X: jnp.ndarray                # (n,2) LOOCV points (**enter the loss function**)
    z: jnp.ndarray                # (n,)
    X_ev: object = None           # (m,2) held-out evaluation points: do not enter the LOOCV
                                  # term of prob.X and do not intersect the kriging conditioning set; their observations still enter
                                  # the fitting objective through the empirical variogram of the whole
                                  # field z; "independent" refers only to the interpolation/evaluation stage.
    z_ev: object = None
    k_nbr: int = 24
    ny: int = 0
    nle: int = 0
    nbr_idx: object = None        # precomputed neighbor indices (n,k); None = recompute at every step

    @staticmethod
    def from_arrays(z, cell_km, n_loocv=600, k_nbr=24, hmax_frac=0.5, seed=0,
                    weight_power=1.0, weight_scheme='n', n_eval=None,
                    precompute_nbr=False):
        """Construct from raw arrays (used in synthetic experiments).

        ``n_eval``: draw an additional set of held-out points ``X_ev`` disjoint from ``X``, for unbiased
        LOOCV evaluation. Because ``X`` also appears in the loss, reporting LOOCV on it would be optimistic.
        """
        z = np.asarray(z, dtype=np.float64)
        gamma, n = vg.variogram_map(z)
        ny, nx = z.shape
        dxy, D = vg.lag_vectors(ny, nx, cell_km)
        w = vg.loss_weights(n, dxy, cell_km, hmax_frac=hmax_frac,
                            power=weight_power, scheme=weight_scheme,
                            gamma=gamma)
        w = w / w.sum()
        rng = np.random.default_rng(seed)
        flat = rng.choice(ny * nx, size=min(n_loocv, ny * nx), replace=False)
        ii, jj = np.unravel_index(flat, (ny, nx))
        X = np.stack([jj * cell_km, ii * cell_km], axis=1)
        Xev = zev = None
        if n_eval:
            rest = np.setdiff1d(np.arange(ny * nx), flat)
            ef = rng.choice(rest, size=min(n_eval, rest.size), replace=False)
            ei, ej = np.unravel_index(ef, (ny, nx))
            Xev = jnp.asarray(np.stack([ej * cell_km, ei * cell_km], axis=1))
            zev = jnp.asarray(z[ei, ej])
        return Problem(
            gamma_emp=jnp.asarray(gamma), weights=jnp.asarray(w),
            dxy=jnp.asarray(dxy), X=jnp.asarray(X), z=jnp.asarray(z[ii, jj]),
            X_ev=Xev, z_ev=zev, k_nbr=k_nbr, ny=ny, nle=len(flat),
            nbr_idx=precompute_nbr_idx(X, k_nbr) if precompute_nbr else None)

    @staticmethod
    def from_mask(z, cell_km, mask, n_loocv=None, k_nbr=24, hmax_frac=0.5,
                  seed=0, precompute_nbr=False):
        """Estimate the variogram and perform kriging **only from the sampled points inside the mask** (for sample size experiments).

        Difference from ``from_arrays``: the latter uses the whole regular grid (n = all grid cells),
        here n = mask.sum() and the number of variogram pairs varies with n. The LOOCV points are the sampled points themselves.
        """
        z = np.asarray(z, dtype=np.float64)
        gamma, n = vg.variogram_map_masked(z, mask)
        ny, nx = z.shape
        dxy, _ = vg.lag_vectors(ny, nx, cell_km)
        w = vg.loss_weights(n, dxy, cell_km, hmax_frac=hmax_frac)
        w = w / w.sum()
        ii, jj = np.where(np.asarray(mask) > 0)
        rng = np.random.default_rng(seed)
        if n_loocv is not None and n_loocv < len(ii):
            sel = rng.choice(len(ii), size=n_loocv, replace=False)
            ii, jj = ii[sel], jj[sel]
        X = np.stack([jj * cell_km, ii * cell_km], axis=1)
        return Problem(gamma_emp=jnp.asarray(gamma), weights=jnp.asarray(w),
                       dxy=jnp.asarray(dxy), X=jnp.asarray(X),
                       z=jnp.asarray(z[ii, jj]), k_nbr=k_nbr, ny=ny, nle=len(ii),
                       nbr_idx=precompute_nbr_idx(X, k_nbr) if precompute_nbr else None)

    @staticmethod
    def build(field, n_loocv=600, k_nbr=24, hmax_frac=0.5, seed=0,
              weight_power=1.0, weight_scheme='n', n_eval=None,
              precompute_nbr=False):
        """Construct from a field object with coordinates (duck typing: ``z/ny/nx/cell_km/x/y``).

        ``gamma_emp`` is estimated from the whole field ``z``; the held-out points ``X_ev`` do not enter the LOOCV term
        and do not intersect the kriging conditioning set; "independent" refers only to the interpolation stage.
        """
        z = field.z
        gamma, n = vg.variogram_map(z)
        dxy, D = vg.lag_vectors(field.ny, field.nx, field.cell_km)
        w = vg.loss_weights(n, dxy, field.cell_km, hmax_frac=hmax_frac,
                            power=weight_power, scheme=weight_scheme,
                            gamma=gamma)
        w = w / w.sum()
        # LOOCV sample points: randomly drawn over the whole grid (keeping grid alignment, so lags fall exactly on tabulated grid points)
        rng = np.random.default_rng(seed)
        ny, nx = z.shape
        flat = rng.choice(ny * nx, size=min(n_loocv, ny * nx), replace=False)
        ii, jj = np.unravel_index(flat, (ny, nx))
        X = np.stack([field.x[jj], field.y[ii]], axis=1)
        Xev = zev = None
        if n_eval:
            rest = np.setdiff1d(np.arange(ny * nx), flat)
            ef = rng.choice(rest, size=min(n_eval, rest.size), replace=False)
            ei, ej = np.unravel_index(ef, (ny, nx))
            Xev = jnp.asarray(np.stack([field.x[ej], field.y[ei]], axis=1))
            zev = jnp.asarray(z[ei, ej])
        return Problem(
            gamma_emp=jnp.asarray(gamma), weights=jnp.asarray(w),
            dxy=jnp.asarray(dxy), X=jnp.asarray(X), z=jnp.asarray(z[ii, jj]),
            X_ev=Xev, z_ev=zev, k_nbr=k_nbr, ny=ny, nle=len(flat),
            nbr_idx=precompute_nbr_idx(X, k_nbr) if precompute_nbr else None)
