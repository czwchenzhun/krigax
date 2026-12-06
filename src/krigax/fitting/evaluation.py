# -*- coding: utf-8 -*-
"""Unified evaluation protocol (generic, independent of any dataset).

Key points:
1. Variogram residuals reflect only **representational capacity**; fair comparison is based on the absolute accuracy at independent evaluation points;
2. The rankings of paired improvement (relative to some baseline) and absolute improvement (relative to a constant-mean prediction at the conditioning points)
   may be opposite; both must be computed side by side and reported in full;
3. If the LOOCV reporting points are the same as the loss points, this is self-evaluation and must not be mixed with an independent evaluation set.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from ..kriging.core import krige, loocv
from .losses import make_loss

__all__ = ["evaluate_model", "predict_grid"]


def predict_grid(model, params, X_cond, z_cond, X_pred, k: int = 32,
                 batch: int = 256):
    """Batched kriging prediction, returning ``(mean, variance)`` as numpy arrays."""
    Xtr = jnp.asarray(np.asarray(X_cond, float))
    ztr = jnp.asarray(np.asarray(z_cond, float).ravel())
    Xp = np.asarray(X_pred, float)
    means, variances = [], []
    for s in range(0, len(Xp), batch):
        pm, pv = krige(model, params, Xtr, ztr,
                       jnp.asarray(Xp[s:s + batch]), k=k)
        means.append(np.asarray(pm))
        variances.append(np.asarray(pv))
    return (np.concatenate(means) if means else np.empty(0),
            np.concatenate(variances) if variances else np.empty(0))


def evaluate_model(model, params, prob, splits=None, batch: int = 256,
                   gamma_ref=None, k: int = 32):
    """Recompute a full set of metrics, returning a dict.

    ``splits`` is ``[(Xtr,ztr,Xev,zev), ...]``; by default, if ``prob`` carries
    ``X_eval/z_eval`` it is used; otherwise no independent evaluation is performed (only in-sample metrics are reported).
    When ``gamma_ref`` is given, ``eps_gamma`` is relative to the true variogram; otherwise it is relative to the empirical variogram.
    """
    fn07, aux07 = make_loss(model, prob, alpha=0.7)
    fn10, _ = make_loss(model, prob, alpha=1.0)
    w = np.asarray(prob.weights, dtype=np.float64)
    g = np.asarray(model.gamma(params, prob.dxy), dtype=np.float64)
    g_emp = np.asarray(prob.gamma_emp, dtype=np.float64)
    ref = g_emp if gamma_ref is None else np.asarray(gamma_ref, dtype=np.float64)
    eps = float(np.sqrt(np.sum(np.maximum(w, 0) * (g - ref) ** 2)))

    lo = loocv(model, params, prob.X, prob.z, k=prob.k_nbr,
               idx=getattr(prob, 'nbr_idx', None))
    out = dict(loss_joint=float(fn07(params)), loss_wls=float(fn10(params)),
               loss_var=float(aux07(params)['lv']),
               loss_loocv=float(aux07(params)['ll']),
               eps_gamma=eps, loocv_rmse=float(lo['rmse']),
               tau2=float(model.nugget(params)))

    if splits is None:
        if prob.X_eval is not None and prob.z_eval is not None:
            splits = [(np.asarray(prob.X), np.asarray(prob.z),
                       np.asarray(prob.X_eval), np.asarray(prob.z_eval))]
        else:
            splits = []
    rmses, consts = [], []
    for Xtr, ztr, Xev, zev in splits:
        if len(zev) == 0:
            continue
        pred, _ = predict_grid(model, params, Xtr, ztr, Xev, k=k, batch=batch)
        zev = np.asarray(zev, float)
        rmses.append(float(np.sqrt(np.mean((pred - zev) ** 2))))
        consts.append(float(np.sqrt(np.mean((float(np.mean(ztr)) - zev) ** 2))))
    if rmses:
        out.update(rmse_eval=float(np.mean(rmses)),
                   rmse_eval_std=float(np.std(rmses)),
                   rmse_eval_splits=[float(v) for v in rmses],
                   rmse_const=float(np.mean(consts)),
                   n_eval=len(splits[0][3]), n_cond=len(splits[0][1]),
                   n_splits=len(rmses))
        # Report both criteria side by side, never just one of them
        base = float(np.mean(consts))
        out['absolute_improvement_pct'] = 100.0 * (out['rmse_eval'] - base) / max(base, 1e-30)
    return out
