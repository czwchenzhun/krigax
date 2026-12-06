# -*- coding: utf-8 -*-
"""Joint loss and optimizers.

    L = alpha * (L_variogram / sum(w * gamma_emp^2))
        + (1 - alpha) * L_LOOCV

* ``L_variogram``: weighted mean-square mismatch of the empirical variogram (weights are normalized).
* ``L_LOOCV``: mean-square error of ordinary kriging leave-one-out predictions (differentiable).

**The denominator is ``sum(w * gamma_emp^2)``, not ``sum(w)``**; ``alpha`` is a nominal weight.
``alpha=0`` keeps only the prediction term (which can cause sill inflation), ``alpha=1`` is pure variogram fitting.
All values can be ablated via the ``alpha`` parameter of :func:`make_loss`, with no need for a separate implementation.

The optimizer must use a **convergence criterion** rather than a fixed number of steps: fixed steps systematically penalize models with more parameters.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from ..kriging.core import loocv_pred

__all__ = [
    "loss_variogram", "loss_loocv", "make_loss", "adam", "lbfgs",
    "fit_until_converged", "flatten_tree",
]


def loss_variogram(model, params, prob):
    g = model.gamma(params, prob.dxy)
    r = g - prob.gamma_emp
    return jnp.sum(prob.weights * r * r)


def loss_loocv(model, params, prob):
    pred, _ = loocv_pred(model, params, prob.X, prob.z,
                         k=prob.k_nbr, idx=getattr(prob, "nbr_idx", None))
    return jnp.mean((prob.z - pred) ** 2)


def make_loss(model, prob, alpha: float = 0.7, w_vario_scale=None):
    """Return ``(loss_fn, aux_fn)``; ``aux_fn`` gives the two components for diagnostics."""
    if w_vario_scale is None:
        w_vario_scale = jnp.sum(prob.weights * prob.gamma_emp ** 2)

    def parts(params):
        return loss_variogram(model, params, prob), loss_loocv(model, params, prob)

    def fn(params):
        lv, ll = parts(params)
        return alpha * (lv / w_vario_scale) + (1 - alpha) * ll

    def aux(params):
        lv, ll = parts(params)
        return dict(lv=lv / w_vario_scale, ll=ll, total=fn(params))

    return fn, aux


def flatten_tree(tree):
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return leaves, treedef


def adam(fn, params, steps: int = 300, lr: float = 3e-2, lr_final=None,
         b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
         clip: float = 5.0, log_every: int = 25, aux_fn=None,
         verbose: bool = False, callback=None):
    """Hand-written Adam (full pytree, cosine annealing + gradient clipping), returning ``(params, history)``."""
    grad_fn = jax.jit(jax.value_and_grad(fn))
    leaves, treedef = flatten_tree(params)
    unpack = lambda ls: jax.tree_util.tree_unflatten(treedef, ls)
    m = [jnp.zeros_like(l) for l in leaves]
    v = [jnp.zeros_like(l) for l in leaves]
    hist = dict(step=[], loss=[])
    if lr_final is None:
        lr_final = lr * 0.03
    for t in range(1, steps + 1):
        frac = (t - 1) / max(steps - 1, 1)
        lr_t = lr_final + 0.5 * (lr - lr_final) * (1 + np.cos(np.pi * frac))
        loss, g = grad_fn(unpack(leaves))
        gleaves, _ = flatten_tree(g)
        nl, nm, nv = [], [], []
        for l, gi, mi, vi in zip(leaves, gleaves, m, v):
            gi = jnp.nan_to_num(gi, nan=0.0, posinf=0.0, neginf=0.0)
            gn = jnp.sqrt(jnp.sum(gi * gi))
            gi = gi * jnp.minimum(1.0, clip / (gn + 1e-12))
            mi = b1 * mi + (1 - b1) * gi
            vi = b2 * vi + (1 - b2) * gi * gi
            mh = mi / (1 - b1 ** t)
            vh = vi / (1 - b2 ** t)
            nl.append(l - lr_t * mh / (jnp.sqrt(vh) + eps))
            nm.append(mi); nv.append(vi)
        leaves, m, v = nl, nm, nv
        hist['step'].append(t)
        hist['loss'].append(float(loss))
        if verbose and (t % log_every == 0 or t == 1):
            print('    step %4d  loss=%.6f' % (t, float(loss)))
        if callback is not None:
            callback(t, unpack(leaves), hist)
    return unpack(leaves), hist


def fit_until_converged(model, params, prob, alpha: float = 0.7,
                        lr: float = 3e-2, chunk: int = 400,
                        max_chunks: int = 6, tol: float = 2e-3,
                        verbose: bool = False):
    """Train using a **convergence criterion**, ensuring models with different parameter counts receive a fair budget."""
    fn, _ = make_loss(model, prob, alpha=alpha)
    prev, hist, c = None, [], 0
    for c in range(1, max_chunks + 1):
        params, h = adam(fn, params, steps=chunk, lr=lr, verbose=verbose)
        loss = h['loss'][-1]
        rel = np.inf if prev is None else (prev - loss) / max(abs(prev), 1e-12)
        hist.append(dict(chunk=c, steps=c * chunk, loss=float(loss),
                         rel=float(rel)))
        if prev is not None and rel < tol:
            break
        prev = loss
    return params, dict(hist=hist, steps=c * chunk, chunks=c)


def lbfgs(fn, params, maxiter: int = 300, verbose: bool = False):
    """scipy L-BFGS-B (with gradients computed by JAX)."""
    from scipy.optimize import minimize
    leaves, treedef = flatten_tree(params)
    shapes = [l.shape for l in leaves]
    sizes = [l.size for l in leaves]
    cuts = np.cumsum(sizes)[:-1]
    unpack = lambda flat: jax.tree_util.tree_unflatten(
        treedef, [jnp.reshape(f, s) for f, s in
                  zip(jnp.split(flat, cuts), shapes)])
    fg = jax.jit(jax.value_and_grad(fn))

    def obj(flat):
        val, g = fg(unpack(jnp.asarray(flat)))
        gl, _ = flatten_tree(g)
        return float(val), np.concatenate([np.asarray(x).ravel() for x in gl])

    x0 = np.concatenate([np.asarray(l).ravel() for l in leaves])
    res = minimize(obj, x0, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, disp=verbose))
    return unpack(jnp.asarray(res.x)), dict(loss=float(res.fun), nit=int(res.nit))
