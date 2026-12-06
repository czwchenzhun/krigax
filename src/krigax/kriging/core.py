# -*- coding: utf-8 -*-
"""Ordinary kriging (OK) and leave-one-out cross-validation

Numerical form
--------
Uses the **covariance form** rather than the variogram form of the system, giving significantly better conditioning:

    [K  1][w]   [k0]
    [1ᵀ 0][μ] = [1 ]

    K_ij = C(h_ij) (i≠j),  K_ii = σ² + τ²  (diagonal includes the nugget)
    k0_i = C(h_i0)        (the prediction point has no nugget)
    ẑ0 = Σ w_i z_i,   σ²_OK = (σ²+τ²) - w·k0 - μ

All models provide (cov_fn, total_var) via `cov_closure`, so the ifft of spectral models is done only once.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp


def pairwise_dxy(X):
    """X (n,2) -> (n,n,2)  X_j - X_i"""
    return X[None, :, :] - X[:, None, :]


def ok_solve(K, k0):
    """Solve the covariance-form ordinary kriging system

    K (...,k,k), k0 (...,k) -> w (...,k), mu (...)
    """
    k = K.shape[-1]
    batch = K.shape[:-2]
    A = jnp.zeros(batch + (k + 1, k + 1), K.dtype)
    A = A.at[..., :k, :k].set(K)
    A = A.at[..., :k, k].set(1.0)
    A = A.at[..., k, :k].set(1.0)
    b = jnp.zeros(batch + (k + 1,), k0.dtype)
    b = b.at[..., :k].set(k0)
    b = b.at[..., k].set(1.0)
    sol = jnp.linalg.solve(A, b[..., None])[..., 0]
    return sol[..., :k], sol[..., k]


def _krige_from_closure(cov_fn, tv, X_data, z_data, X_pred, k=32):
    k = int(min(k, X_data.shape[0]))
    dxy = X_pred[:, None, :] - X_data[None, :, :]          # (m,n,2)
    d2 = jnp.sum(dxy * dxy, axis=-1)
    idx = jnp.argsort(d2, axis=1)[:, :k]
    dxy_n = jnp.take_along_axis(dxy, idx[..., None], axis=1)
    zn = z_data[idx]

    _blk = getattr(cov_fn, 'block', None)
    if _blk is not None:
        K = _blk(dxy_n)                                    # avoid (m,k,k,J) intermediates
    else:
        diff = dxy_n[:, None, :, :] - dxy_n[:, :, None, :]  # (m,k,k,2)
        K = cov_fn(diff)
    K = jnp.where(jnp.eye(k, dtype=bool), tv, K)
    k0 = cov_fn(dxy_n)

    w, mu = ok_solve(K, k0)
    mean = jnp.sum(w * zn, axis=1)
    var = jnp.maximum(tv - jnp.sum(w * k0, axis=1) - mu, 0.0)
    return mean, var


def krige(model, params, X_data, z_data, X_pred, k=32):
    """Local-neighborhood ordinary kriging -> (mean, var)"""
    cov_fn, tv = model.cov_closure(params)
    return _krige_from_closure(cov_fn, tv, X_data, z_data, X_pred, k=k)


def loocv_pred(model, params, X, z, k=24, idx=None):
    """Differentiable LOOCV core: returns (pred, var)

    idx : precomputed neighbor indices (n,k). **Geometry-only, independent of parameters**,
          so repeating argsort at every step is pure waste (measured at 43% of a step, see prof_fit.py).
          Passing idx avoids this, and **does not change any numerical result**
          (it must be precomputed with a stable sort, see `fit.precompute_nbr`).
    """
    n = X.shape[0]
    k = int(min(k, n - 1))
    cov_fn, tv = model.cov_closure(params)

    D = pairwise_dxy(X)
    if idx is None:
        d2 = jnp.sum(D * D, axis=-1) + jnp.eye(n) * 1e18
        idx = jnp.argsort(d2, axis=1)[:, :k]

    dxy = jnp.take_along_axis(D, idx[..., None], axis=1)   # (n,k,2)
    zn = z[idx]

    _blk = getattr(cov_fn, 'block', None)
    if _blk is not None:
        K = _blk(dxy)                                      # avoid (n,k,k,J) intermediates
    else:
        diff = dxy[:, None, :, :] - dxy[:, :, None, :]
        K = cov_fn(diff)
    K = jnp.where(jnp.eye(k, dtype=bool), tv, K)
    k0 = cov_fn(dxy)

    w, mu = ok_solve(K, k0)
    pred = jnp.sum(w * zn, axis=1)
    var = jnp.maximum(tv - jnp.sum(w * k0, axis=1) - mu, 0.0)
    return pred, var


def loocv(model, params, X, z, k=24, idx=None):
    """LOOCV error statistics (non-differentiable, for reporting)"""
    pred, var = loocv_pred(model, params, X, z, k=k, idx=idx)
    err = z - pred
    return dict(pred=pred, var=var, err=err,
                mse=float(jnp.mean(err ** 2)),
                rmse=float(jnp.sqrt(jnp.mean(err ** 2))),
                mae=float(jnp.mean(jnp.abs(err))),
                bias=float(jnp.mean(err)),
                mee=float(jnp.mean(err ** 2 / jnp.maximum(var, 1e-12))),
                r2=float(1 - jnp.sum(err ** 2) / jnp.sum((z - z.mean()) ** 2)))
