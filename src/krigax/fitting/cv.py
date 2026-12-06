# -*- coding: utf-8 -*-
"""CV-WLS: K-fold cross-validation over variogram lag points, used to select the number of structures K.

Fitting on the in-fold data and evaluating on the out-of-fold data, **without ever touching the kriging evaluation labels**; unlike ``oracle``,
it can be used when no held-out evaluation set is available.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .wls import wls_least_squares

__all__ = ["cv_wls"]


def cv_wls(model, p0, prob, folds: int = 5, seed: int = 0,
           max_nfev: int = 180):
    """Return the mean out-of-fold weighted variogram error (a scalar, lower is better)."""
    shape = np.asarray(prob.weights).shape
    w = np.asarray(prob.weights, dtype=np.float64).ravel()
    idx = np.flatnonzero(w > 0)
    if len(idx) < folds:
        raise ValueError("not enough non-zero lags for %d folds" % folds)
    order = np.random.default_rng(7700 + seed).permutation(idx)
    parts = np.array_split(order, folds)
    ge = jnp.asarray(prob.gamma_emp).ravel()
    total = 0.0
    for part in parts:
        wtr = w.copy()
        wtr[part] = 0.0
        wtr /= max(wtr.sum(), 1e-30)
        wte = np.zeros_like(w)
        wte[part] = w[part]
        wte /= max(wte.sum(), 1e-30)
        p, _ = wls_least_squares(model, p0, prob, max_nfev=max_nfev,
                                 weights=jnp.asarray(wtr.reshape(shape)))
        g = jnp.asarray(model.gamma(p, prob.dxy)).ravel()
        total += float(jnp.sum(jnp.asarray(wte) * (g - ge) ** 2))
    return total / folds
