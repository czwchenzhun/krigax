# -*- coding: utf-8 -*-
"""Unified variogram fitting entry point :func:`fit_variogram`.

**All** fitting methods used in the paper are dispatched here; ``mat2`` (the fixed two-structure preset) is not among them:

============  ==========================================================
``method=``    Implementation

``joint``      Joint loss ``alpha*L_var/scale + (1-alpha)*L_LOOCV`` +
               Adam convergence criterion

``wls``        Pure weighted least squares (``least_squares`` +
               ``jax.jacfwd``)

``adam_wls``   ``alpha=1`` Adam path (avoids a dense Jacobian for
               high-dimensional spectral models)

``nnls``       Global NNLS optimum for Shapiro–Botha / PointMass linear
               weights

``pso``        K=2..5 nested Matérn, gbest PSO + top-3 refinement + K
               selection

``cv_wls``     Same as above, but selects K by K-fold out-of-fold
               variogram error
============  ==========================================================

``alpha`` may take any value in ``[0,1]`` for alpha ablation, without requiring a separate implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from ..models import make_model, NuggetFloor
from .wls import calibrate as _calibrate, wls_objective
from .nnls import fit_nnls
from .pso import fit_nested_pso
from .evaluation import evaluate_model, predict_grid
from .losses import make_loss

__all__ = ["FitResult", "fit_variogram", "METHODS"]

METHODS = ("joint", "wls", "adam_wls", "nnls", "pso", "cv_wls")


@dataclass
class FitResult:
    """Result of a single fit; holds the model, parameters and all candidates, for verification and multi-criterion reporting."""

    model: object
    params: dict
    method: str
    problem: object
    alpha: float = 0.7
    K: int | None = None
    info: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    by_rule: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    # -- Use as a covariance/variogram model -----------------------------------------
    def gamma(self, dxy):
        return self.model.gamma(self.params, dxy)

    def covariance(self, dxy):
        return self.model.cov_smooth(self.params, dxy)

    def spectrum(self):
        if not hasattr(self.model, 'spectrum'):
            raise AttributeError("this model has no explicit spectrum")
        return self.model.spectrum(self.params)

    def total_variance(self):
        return float(self.model.total_variance(self.params))

    def describe(self):
        d = dict(method=self.method, K=self.K, alpha=self.alpha,
                 n_params=getattr(self.model, 'n_params', None))
        if hasattr(self.model, 'describe'):
            d.update(self.model.describe(self.params))
        d.update(self.info)
        return d

    # -- Kriging / conditional simulation ------------------------------------------------
    def predict(self, X_cond, z_cond, X_pred, k: int = 32, batch: int = 256):
        return predict_grid(self.model, self.params, X_cond, z_cond,
                            X_pred, k=k, batch=batch)

    def evaluate(self, splits=None, batch: int = 256, gamma_ref=None):
        self.metrics = evaluate_model(self.model, self.params, self.problem,
                                      splits=splits, batch=batch,
                                      gamma_ref=gamma_ref)
        return self.metrics

    def variogram_object(self):
        """Wrap the fit result into a variogram object that can be passed directly to ``OK/SK``."""
        from ..variogram.classical import IsotropicVariogram  # noqa: F401
        model, p = self.model, self.params

        class _Fitted:
            expects_vectors = True
            name = getattr(model, 'name', 'fitted')

            def __call__(self, vecs):
                import jax.numpy as jnp
                return model.gamma(p, jnp.asarray(vecs))

        return _Fitted()


def fit_variogram(prob, model: str = "matern", method: str = "joint", *,
                  K: int | None = None, alpha: float = 0.7,
                  ks=(2, 3, 4, 5), selection: str = "bestWLS",
                  cell: float | None = None, N: int = 128,
                  floor: float = 0.0, nus=None, restarts: int = 2,
                  pso_particles: int = 36, pso_iters: int = 220,
                  max_nfev: int = 180, cv_folds: int = 0, lr: float = 3e-2,
                  converged_kwargs=None, seed: int = 0, verbose: bool = False,
                  evaluate: bool = False, splits=None, **model_kw):
    """Fit a variogram / covariance model.

    Parameters
    ----------
    prob : :class:`krigax.fitting.VariogramProblem`
    model : ``matern`` | ``nested_matern`` | ``spectral`` | ``shapiro_botha``
            | ``point_mass`` | ``matern_hole``
    method : see :data:`METHODS`
    K : number of nested structures; searched over ``ks`` for ``pso`` / ``cv_wls``, must be given explicitly for other methods.
    alpha : weight of the joint loss (``alpha=0`` pure prediction, ``alpha=1`` pure variogram).
    selection : rule for selecting K; default ``bestWLS`` (does not peek at the evaluation set).
    floor : lower bound on the nugget (a safety fuse, not a tuning knob); typically ``0.02~0.05 * Var(z)``.
    evaluate : whether to recompute the full metrics immediately.

    Returns
    -------
    :class:`FitResult`
    """
    method = method.lower()
    if method not in METHODS:
        raise ValueError("unknown method %r; available: %s" % (method, METHODS))
    c = prob.cell if cell is None else float(cell)
    scale = float(np.std(np.asarray(prob.z)) or 1.0)

    if method in ('pso', 'cv_wls'):
        if model not in ('nested_matern', 'nested', 'mats', 'matern'):
            raise ValueError("pso/cv_wls fit nested Matérn; set model='nested_matern'")
        res = fit_nested_pso(
            prob, ks=ks, nus=nus, floor=floor, restarts=restarts,
            pso_particles=pso_particles, pso_iters=pso_iters,
            max_nfev=max_nfev,
            cv_folds=(cv_folds or 5) if method == 'cv_wls' else cv_folds,
            selection=('CV-WLS' if method == 'cv_wls' else selection),
            seed=seed, verbose=verbose)
        chosen = res['selected']
        out = FitResult(model=chosen['model'], params=chosen['params'],
                        method=method, problem=prob, alpha=1.0,
                        K=int(chosen['K']), candidates=res['candidates'],
                        by_rule=res['by_rule'],
                        info=dict(solver='memetic-PSO+bestWLS',
                                  selection=res['selection'],
                                  ks=list(ks), floor=floor,
                                  loss_wls=float(chosen['loss_wls']),
                                  cv_wls=chosen.get('cv_wls')))
        if evaluate:
            out.evaluate(splits=splits)
        return out

    k_eff = K
    if model in ('nested_matern', 'nested', 'mats') and K is None:
        raise ValueError("nested_matern requires an explicit K; "
                         "krigax has no fixed two-structure preset")
    if method == 'nnls':
        if model not in ('shapiro_botha', 'isos', 'point_mass', 'pm'):
            raise ValueError("nnls needs a linear-in-weights model "
                             "(shapiro_botha / point_mass)")
        k_eff = 0

    m = make_model(model, cell=c, K=k_eff, nus=nus, N=N, scale=scale,
                   n_cells=model_kw.pop('n_cells', None), **model_kw)
    mf = NuggetFloor(m, floor) if floor > 0 else m
    p0 = m.init_params(var_target=scale ** 2, nugget=0.05 * scale ** 2, seed=seed)

    if method == 'nnls':
        params, info = fit_nnls(mf, prob, seed=seed)
    else:
        params, info = _calibrate(mf, p0, prob, method=method, alpha=alpha,
                                  lr=lr, max_nfev=max_nfev,
                                  converged_kwargs=converged_kwargs)

    info.update(model=m.name, n_params=getattr(m, 'n_params', None),
                floor=floor, alpha=alpha if method == 'joint' else
                (1.0 if method in ('wls', 'adam_wls') else None))
    info['loss_wls'] = wls_objective(mf, params, prob)
    out = FitResult(model=mf, params=params, method=method, problem=prob,
                    alpha=alpha, K=k_eff, info=info)
    if evaluate:
        out.evaluate(splits=splits)
    return out
