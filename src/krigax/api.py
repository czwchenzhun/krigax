# -*- coding: utf-8 -*-
"""Simple, easy-to-use high-level API: :class:`Krigax`.

Three lines to go from "variogram fitting -> kriging -> conditional simulation":

>>> import krigax as kx
>>> est = kx.Krigax(model="nested_matern", method="pso", cell=1.0)
>>> est.fit(z=field)                      # or est.fit(X=coords, y=values)
>>> mean, var = est.predict(query_points)
>>> sims = est.simulate(query_points, n_real=8)

Design principles
----------------
* Accepts only arrays and numbers: **knows no dataset names, fixed windows, or output directories**;
* All paper fitting methods are invoked through combinations of ``model=`` / ``method=`` / ``alpha=``;
* The low-level API (``VariogramProblem`` / ``fit_variogram`` / ``krige`` / ``sgs``)
  is fully retained; the high-level layer is merely a thin wrapper;
* Evaluation points and calibration points are strictly disjoint; the report gives both paired improvement and absolute accuracy.
"""
from __future__ import annotations

import inspect
import numpy as np

from .config import X64_DEFAULT, enable_x64
from .variogram import empirical as emp
from .fitting import VariogramProblem, fit_variogram, FitResult, METHODS
from .fitting.evaluation import predict_grid
from .simulation import sgs
from .metrics import rmse

__all__ = ["Krigax"]


class Krigax:
    """Integrated estimator combining variogram fitting + kriging + conditional simulation.

    Parameters
    ----------
    model : ``matern`` | ``nested_matern`` | ``spectral`` | ``shapiro_botha``
            | ``point_mass`` | ``matern_hole``
    method : ``joint`` | ``wls`` | ``adam_wls`` | ``nnls`` | ``pso`` | ``cv_wls``
    alpha : weight of the joint loss; ``0`` means pure leave-one-out prediction, ``1`` means pure variogram fitting.
    K : number of nested structures (required when ``model='nested_matern'`` and ``method!='pso'``).
    ks : candidate numbers of structures for ``method='pso'``.
    selection : rule for selecting K, default ``bestWLS`` (does not peek at the evaluation set).
    cell : coordinate spacing / spectral-model cell size; can be overridden by ``fit()``.
    nugget_floor : lower bound on the nugget (a safety fuse, not a tuning knob).
    seed : random seed (LOOCV subsampling, initialization, PSO).
    """

    def __init__(self, model: str = "matern", method: str = "joint", *,
                 alpha: float = 0.7, K: int | None = None,
                 ks=(2, 3, 4, 5), selection: str = "bestWLS",
                 cell: float = 1.0, n_loocv: int = 600, k_nbr: int = 24,
                 nugget_floor: float = 0.0, signed: bool = False,
                 seed: int = 0, **fit_kw):
        if method not in METHODS:
            raise ValueError("unknown method %r; available: %s" % (method, METHODS))
        # Only the high-level entry point takes over global precision; importing the low-level API has no side effects.
        # KRIGAX_X64=0 preserves the host default (float32) precision.
        if X64_DEFAULT:
            enable_x64(True)
        self.model_name = model
        self.method = method
        self.alpha = float(alpha)
        self.K = K
        self.ks = tuple(ks)
        self.selection = selection
        self.cell = float(cell)
        self.n_loocv = int(n_loocv)
        self.k_nbr = int(k_nbr)
        self.nugget_floor = float(nugget_floor)
        self.signed = bool(signed)
        self.seed = int(seed)
        self.fit_kw = fit_kw

        self.problem_ = None
        self.result_ = None
        self.X_cond_ = None
        self.z_cond_ = None
        self.z_field_ = None

    # ------------------------------------------------------------------ Fitting
    def fit(self, z=None, *, X=None, y=None, cell: float | None = None,
            X_cond=None, z_cond=None, evaluate: bool = True, splits=None,
            **problem_kw):
        """Fit from a 2D gridded field or a point cloud, and return self.

        ``z`` is a ``(ny,nx)`` regular gridded field; alternatively provide ``X=(n,d)`` and ``y=(n,)``.
        ``X_cond/z_cond`` can override the default conditioning data (``prob.X/prob.z`` is used by default).
        ``evaluate=True`` (the default) immediately recomputes the full metrics on independent
        evaluation points, so that :attr:`report_` is non-empty; for large fields, set it to
        ``False`` for speed and call :meth:`evaluate` manually later.
        """
        c = self.cell if cell is None else float(cell)
        n_eval = problem_kw.pop('n_eval', None)
        if n_eval is None and z is not None:
            ny, nx = np.asarray(z).shape
            n_eval = max(1, min(400, (ny * nx) // 4))
        pkw = dict(n_loocv=self.n_loocv, k_nbr=self.k_nbr, seed=self.seed,
                   n_eval=n_eval, eval_frac=problem_kw.pop('eval_frac', 0.25))
        pkw.update(problem_kw)

        def only(fn, d):
            allowed = inspect.signature(fn).parameters
            return {k: v for k, v in d.items() if k in allowed}

        if z is not None:
            self.z_field_ = np.asarray(z, dtype=float)
            self.problem_ = VariogramProblem.from_grid(
                self.z_field_, cell=c, signed=self.signed,
                **only(VariogramProblem.from_grid, pkw))
            ny, nx = self.z_field_.shape
            ii, jj = np.mgrid[0:ny, 0:nx]
            full_X = np.column_stack([jj.ravel() * c, ii.ravel() * c])
            full_z = self.z_field_.ravel()
        elif X is not None and y is not None:
            self.problem_ = VariogramProblem.from_points(
                X, y, cell=c, **only(VariogramProblem.from_points, pkw))
            full_X = np.asarray(X, float)
            full_z = np.asarray(y, float).ravel()
        else:
            raise ValueError("provide z (2D field) or (X, y)")

        if X_cond is None or z_cond is None:
            self.X_cond_ = np.asarray(self.problem_.X, float)
            self.z_cond_ = np.asarray(self.problem_.z, float).ravel()
        else:
            self.X_cond_ = np.asarray(X_cond, float)
            self.z_cond_ = np.asarray(z_cond, float).ravel()
        self._full_X, self._full_z = full_X, full_z

        self.result_ = fit_variogram(
            self.problem_, model=self.model_name, method=self.method,
            K=self.K, alpha=self.alpha, ks=self.ks,
            selection=self.selection, cell=c,
            floor=self.nugget_floor, seed=self.seed,
            evaluate=evaluate, splits=splits, **self.fit_kw)
        return self

    @classmethod
    def from_grid(cls, z, cell: float = 1.0, **kw):
        """Construct and fit immediately from a gridded field."""
        return cls(cell=cell, **kw).fit(z=z, cell=cell)

    @classmethod
    def from_points(cls, X, y, cell: float = 1.0, **kw):
        """Construct and fit immediately from a point cloud."""
        return cls(cell=cell, **kw).fit(X=X, y=y, cell=cell)

    # ------------------------------------------------------------------ Usage
    def _ready(self):
        if self.result_ is None:
            raise RuntimeError("call .fit() first")
        return self.result_

    @property
    def params_(self):
        return self._ready().params

    @property
    def model_(self):
        return self._ready().model

    @property
    def report_(self):
        return self._ready().metrics

    def variogram(self, dxy=None):
        """Return the model variogram; by default evaluated at ``problem_.dxy``."""
        r = self._ready()
        if dxy is None:
            dxy = self.problem_.dxy
        return np.asarray(r.gamma(dxy))

    def predict(self, points, X_cond=None, z_cond=None, k: int = 32,
                batch: int = 256):
        """Ordinary kriging prediction, returning ``(mean, variance)``."""
        r = self._ready()
        Xc = self.X_cond_ if X_cond is None else np.asarray(X_cond, float)
        zc = self.z_cond_ if z_cond is None else np.asarray(z_cond, float).ravel()
        return predict_grid(r.model, r.params, Xc, zc,
                            np.asarray(points, float), k=k, batch=batch)

    def simulate(self, points, n_real: int = 8, seed: int = 0,
                 k: int = 24, X_cond=None, z_cond=None):
        """Sequential Gaussian conditional simulation, returning ``(n_real, n_points)``."""
        r = self._ready()
        Xc = self.X_cond_ if X_cond is None else np.asarray(X_cond, float)
        zc = self.z_cond_ if z_cond is None else np.asarray(z_cond, float).ravel()
        return sgs(r.model, r.params, Xc, zc, np.asarray(points, float),
                   k=k, n_real=n_real, seed=seed)

    def evaluate(self, splits=None, batch: int = 256):
        """Recompute the full metrics (both paired and absolute criteria)."""
        return self._ready().evaluate(splits=splits, batch=batch)

    def score(self, X, y, k: int = 32):
        """RMSE on independent points (lower is better)."""
        pred, _ = self.predict(X, k=k)
        return rmse(pred, np.asarray(y, float))

    def describe(self):
        d = dict(model=self.model_name, method=self.method, alpha=self.alpha,
                 K=self.K, cell=self.cell, seed=self.seed)
        if self.problem_ is not None:
            d['problem'] = self.problem_.describe()
        if self.result_ is not None:
            d['fit'] = self.result_.describe()
            d['candidate_K_by_rule'] = self.result_.by_rule
            if self.result_.metrics:
                d['metrics'] = self.result_.metrics
        return d
