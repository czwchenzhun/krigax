# -*- coding: utf-8 -*-
"""Sequential Gaussian conditional simulation (SGS).

Implementation highlights
--------
* Once the random path is fixed, "the neighbor indices and distances at each step" depend only on geometry, not on values,
  so they are precomputed once and ``lax.scan`` walks the entire random path;
* The covariance blocks and target-point covariances are computed once outside the scan, leaving only gathers + small linear solves inside;
* ``n_real`` is the batch dimension, so a single forward pass produces N equiprobable realizations.

The coordinate dimension ``d`` is inferred from the input (a 2D spectral model gives 2; an arbitrary-dimensional covariance closure gives the corresponding dimension).
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

from ..kriging.core import ok_solve


def _nearest(cand_xy, target_xy, k):
    d2 = np.sum((cand_xy - target_xy) ** 2, axis=1)
    idx = np.argpartition(d2, min(k, len(d2) - 1))[:k]
    return idx, np.sqrt(d2[idx])


def sgs(model, params, X_cond, z_cond, X_sim, k=24, n_real=8, seed=0):
    """Sequential Gaussian simulation

    Returns
    -------
    sims : (n_real, n_s) simulated values (in standardized space)
    """
    X_cond = np.asarray(X_cond, dtype=np.float64)
    z_cond = np.asarray(z_cond, dtype=np.float64)
    X_sim = np.asarray(X_sim, dtype=np.float64)
    n_c, n_s = len(z_cond), len(X_sim)
    k = int(min(k, n_c))
    d = X_cond.shape[1]

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_s)
    all_xy = np.concatenate([X_cond, X_sim[order]], axis=0)

    nb_idx = np.zeros((n_s, k), dtype=np.int32)
    Hv = np.zeros((n_s, k, k, d), dtype=np.float32)       # lag vectors between neighbors
    h0v = np.zeros((n_s, k, d), dtype=np.float32)         # neighbors to the target point
    eps = rng.standard_normal((n_s, n_real)).astype(np.float32)

    for t in range(n_s):
        pos = n_c + t
        cand = all_xy[:pos]
        idx, dist = _nearest(cand, all_xy[pos], k)
        nb_idx[t] = idx
        P = cand[idx]
        Hv[t] = P[:, None, :] - P[None, :, :]
        h0v[t] = all_xy[pos] - P

    cov_fn, tv = model.cov_closure(params)
    G_all = cov_fn(jnp.asarray(Hv))
    G_all = jnp.where(jnp.eye(k, dtype=bool)[None], tv, G_all)
    g0_all = cov_fn(jnp.asarray(h0v))

    def body(vals, xs):
        t, gi, G, g0, e = xs
        nb_vals = jnp.take(vals, gi, axis=1)               # (n_real,k)
        w, mu = ok_solve(G, g0)
        mean = nb_vals @ w
        var = jnp.maximum(tv - jnp.sum(w * g0) - mu, 0.0)
        draw = mean + jnp.sqrt(var) * e
        vals = vals.at[:, n_c + t].set(draw)
        return vals, draw

    init = jnp.concatenate(
        [jnp.broadcast_to(jnp.asarray(z_cond)[None, :], (n_real, n_c)),
         jnp.zeros((n_real, n_s))], axis=1)

    vals, draws = jax.lax.scan(
        body, init,
        (jnp.arange(n_s), jnp.asarray(nb_idx), G_all, g0_all, jnp.asarray(eps)))

    sims = np.asarray(vals[:, n_c:])[:, np.argsort(order)]
    return sims
