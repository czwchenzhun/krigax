# -*- coding: utf-8 -*-
"""Pure weighted least squares variogram fitting (WLS).

    min_theta  sum_h w(h) * (gamma_model(h; theta) - gamma_emp(h))^2

Uses ``scipy.optimize.least_squares`` + an **analytic Jacobian** (``jax.jacfwd``).
A numerical Jacobian is quantized to zero under JAX's default float32, causing the solver to stall at the initial value,
so automatic differentiation must be used. Residuals must be ``.ravel()``-ed into one dimension.

The fitter depends only on the model's unified interface ``model.gamma(params, dxy)`` and
``VariogramProblem``, and is independent of the data source, dataset and evaluation-set split.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

from .losses import fit_until_converged, make_loss

__all__ = ["wls_least_squares", "perturbed_init", "calibrate", "wls_objective"]


def _flatten_unpack(p0):
    leaves, treedef = jax.tree_util.tree_flatten(p0)
    shapes = [l.shape for l in leaves]
    sizes = [l.size for l in leaves]
    cuts = np.cumsum(sizes)[:-1]

    def unpack(flat):
        return jax.tree_util.tree_unflatten(
            treedef, [jnp.reshape(f, s) for f, s in
                      zip(jnp.split(jnp.asarray(flat), cuts), shapes)])

    x0 = np.concatenate([np.asarray(l).ravel() for l in leaves]).astype(float)
    return unpack, x0


def wls_least_squares(model, p0, prob, max_nfev: int = 180, weights=None):
    """Pure WLS solution. ``weights`` is only used as the in-fold mask for CV-WLS, defaulting to ``prob.weights``."""
    unpack, x0 = _flatten_unpack(p0)
    w = prob.weights if weights is None else weights
    sw = jnp.sqrt(jnp.maximum(w, 0.0))     # tiny negative floating-point weights would make sqrt produce NaN
    ge, dxy = prob.gamma_emp, prob.dxy

    @jax.jit
    def resid(flat):
        return ((model.gamma(unpack(flat), dxy) - ge) * sw).ravel()

    jac_fn = jax.jit(jax.jacfwd(resid))

    def fun(x):
        return np.asarray(resid(jnp.asarray(x)), dtype=np.float64)

    def jac(x):
        return np.asarray(jac_fn(jnp.asarray(x)), dtype=np.float64)

    out = least_squares(fun, x0, jac=jac, method='trf', x_scale='jac',
                        max_nfev=max_nfev, xtol=1e-10, ftol=1e-10,
                        gtol=1e-10)
    info = dict(nfev=int(out.nfev), njev=int(getattr(out, 'njev', 0)),
                cost=float(out.cost), optimality=float(out.optimality),
                status=int(out.status), solver='least_squares+jacfwd')
    return unpack(jnp.asarray(out.x)), info


def wls_objective(model, params, prob):
    """Weighted residual sum of squares (a scalar objective for model selection and CV)."""
    g = jnp.asarray(model.gamma(params, prob.dxy))
    return float(jnp.sum(jnp.maximum(prob.weights, 0.0) *
                         (g - prob.gamma_emp) ** 2))


def perturbed_init(model, restart: int = 0):
    """Multi-start: ``restart=0`` is the default initial value; the others add perturbations to the raw parameters."""
    p0 = model.init_params(seed=restart)
    if restart == 0:
        return p0
    K = getattr(model, 'K', 1)
    rng = np.random.default_rng(4100 + restart)
    for key, scale in (('raw_range', 0.9), ('raw_ratio', 0.9),
                       ('raw_sigma2', 0.6)):
        if key in p0:
            p0[key] = jnp.asarray(np.asarray(p0[key]) +
                                  rng.normal(0.0, scale, K))
    return p0


def calibrate(model, p0, prob, method: str = "wls", alpha: float = 0.7,
              lr: float = 3e-2, max_nfev: int = 180, converged_kwargs=None):
    """Dispatch of calibration methods: unifying the pure WLS and joint-loss paths under one entry point.

    ``method``:
      * ``wls``   pure weighted least squares (analytic Jacobian);
      * ``joint`` joint loss + Adam + convergence criterion;
      * ``adam_wls``  Adam path with ``alpha=1`` (avoids a dense Jacobian for high-dimensional spectral models).

    Returns ``(params, info)``.
    """
    if method == 'wls':
        return wls_least_squares(model, p0, prob, max_nfev=max_nfev)
    if method in ('joint', 'adam_wls'):
        a = alpha if method == 'joint' else 1.0
        kw = dict(lr=lr, alpha=a)
        kw.update(converged_kwargs or {})
        p, info = fit_until_converged(model, p0, prob, **kw)
        info.update(solver='adam+convergence', alpha=a)
        return p, info
    raise ValueError("unknown calibration %r (wls / joint / adam_wls)" % method)
