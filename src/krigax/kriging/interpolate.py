# -*- coding: utf-8 -*-
"""Scattered-point interpolators: IDW, ordinary kriging, simple kriging.

The ``IDW`` / ``OK`` / ``SK`` classes expose one API with two backends:
``backend='jax'`` is the default, and ``backend='numpy'`` is retained as a
reference implementation. There is no TensorFlow / Keras dependency.

``samples`` is ``(n, d+1)`` with the attribute in the last column; the separated form
``IDW(coords=X, values=z)`` is also supported. The dimensionality ``d`` is inferred from the number of coordinate columns,
and ``mode='2d'/'3d'`` is retained only for compatibility.
"""
from __future__ import annotations

from typing import Callable
import numpy as np
from scipy.spatial import cKDTree

from ..utils import as_samples, kfold_split
from . import batch

__all__ = ["IDW", "OK", "SK", "JAXIDW", "JAXOK", "JAXSK", "interpolate"]


def _gamma_vec(variogram, vecs):
    """Apply the variogram to lag vectors; isotropic models first take the magnitude."""
    v = np.asarray(vecs)
    if getattr(variogram, "expects_vectors", False):
        return np.asarray(variogram(v))
    d = np.linalg.norm(v, axis=-1)
    if variogram is None:
        return d
    return np.asarray(variogram(d))


def _gamma_dist(variogram, dist):
    if variogram is None:
        return np.asarray(dist, dtype=float)
    return np.asarray(variogram(dist))


class _Base:
    def __init__(self, samples=None, coords=None, values=None, mode="2d",
                 backend: str = "jax", chunk_size: int = 10000,
                 solver: str = "solve", jitter: float = 0.0):
        self.samples = as_samples(
            samples if samples is not None else coords, values=values)[0]
        # Dimensionality is inferred from the data; mode is retained for API compatibility.
        self.dim = self.samples.shape[1] - 1
        self.mode = mode
        self.backend = backend
        self.chunk_size = int(chunk_size)
        self.solver = solver
        self.jitter = float(jitter)
        self._alpha = 2.0
        self._extra_kwargs = {}
        self._inner_cache = {}
        self._tree = cKDTree(self.samples[:, :self.dim])

    # -- Internal: semivariance matrix between sample points ---------------------------------
    def _inner_vars(self, variogram):
        key = id(variogram)
        if key not in self._inner_cache:
            X = self.samples[:, :self.dim]
            vecs = X[None, :, :] - X[:, None, :]
            self._inner_cache[key] = _gamma_vec(variogram, vecs)
        return self._inner_cache[key]

    def _arrays(self, points, N, variogram):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        N = int(min(N, self.samples.shape[0]))
        nbd, nb_idx = self._tree.query(points, k=N, eps=0.0)
        if N == 1:
            nbd, nb_idx = nbd[:, None], nb_idx[:, None]
        nbd = np.asarray(nbd, dtype=float)
        nb_idx = np.asarray(nb_idx, dtype=np.int64)

        inner = self._inner_vars(variogram)
        kmat = inner[nb_idx[:, :, None], nb_idx[:, None, :]].copy()
        # Zero the diagonal of the neighborhood semivariance matrix
        ar = np.arange(N)
        kmat[:, ar, ar] = 0.0

        if getattr(variogram, "expects_vectors", False):
            vecs = self.samples[nb_idx, :self.dim] - points[:, None, :]
            mvec = _gamma_vec(variogram, vecs)
        else:
            mvec = _gamma_dist(variogram, nbd)
        vals = self.samples[nb_idx, self.dim]
        return kmat, mvec, vals, nbd, nb_idx

    # -- Solver -------------------------------------------------------------
    def _solve(self, arrays, kind):
        if kind == "idw":
            h, v = arrays
            if self.backend == "jax":
                return batch.run_batched((h, v), "idw",
                                         chunk_size=self.chunk_size,
                                         solver=self.solver, jitter=self.jitter,
                                         alpha=self._alpha)[0]
            inv = 1.0 / (h ** self._alpha + 1e-8)
            return np.sum(inv / inv.sum(-1, keepdims=True) * v, axis=-1)

        K, g, v = arrays
        if kind == "ok":
            m, k = g.shape
            A = np.ones((m, k + 1, k + 1), dtype=float)
            A[:, :k, :k] = K
            A[:, k, k] = 0.0
            b = np.ones((m, k + 1), dtype=float)
            b[:, :k] = g
            args = (A, b, v)
        else:
            args = (K, g, v)

        if self.backend == "jax":
            return batch.run_batched(args, kind, chunk_size=self.chunk_size,
                                     solver=self.solver, jitter=self.jitter)
        est = np.empty(len(v))
        sigma = np.empty(len(v))
        for i in range(len(v)):
            Aa = args[0][i]
            bb = args[1][i]
            try:
                lam = np.linalg.inv(Aa).dot(bb)
            except np.linalg.LinAlgError:
                lam = np.linalg.pinv(Aa).dot(bb)
            if kind == "ok":
                est[i] = np.dot(lam[:k], v[i])
            else:
                mean = v[i].mean()
                est[i] = np.dot(lam, v[i]) + mean * (1 - lam.sum())
            sigma[i] = np.dot(lam, bb)
        return est, sigma

    # -- Cross-validation ---------------------------------------------------------
    def _loo_arrays(self, N, variogram):
        X = self.samples[:, :self.dim]
        N = int(min(N, self.samples.shape[0] - 1))
        nbd, nb_idx = self._tree.query(X, k=N + 1, eps=0.0)
        if N == 1:
            nbd, nb_idx = nbd[:, None], nb_idx[:, None]
        nb_idx, nbd = nb_idx[:, 1:], nbd[:, 1:]
        inner = self._inner_vars(variogram)
        K = inner[nb_idx[:, :, None], nb_idx[:, None, :]].copy()
        ar = np.arange(N)
        K[:, ar, ar] = 0.0
        if getattr(variogram, "expects_vectors", False):
            vecs = self.samples[nb_idx, :self.dim] - X[:, None, :]
            g = _gamma_vec(variogram, vecs)
        else:
            g = _gamma_dist(variogram, nbd)
        return K, g, self.samples[nb_idx, self.dim]

    def cross_validate(self, N=8, variogram=None):
        """Leave-one-out cross-validation, returning ``(mean|error|, std|error|, errors)``."""
        arrays = self._loo_arrays(N, variogram)
        est, _ = self._solve(arrays, self._kind)
        err = est - self.samples[:, self.dim]
        a = np.abs(err)
        return float(a.mean()), float(a.std()), err

    crossValidate = cross_validate

    def cross_validate_kfold(self, K=10, N=8, variogram=None):
        """K-fold cross-validation, returning ``(fold_means, fold_stds, fold_errors)``."""
        folds = kfold_split(self.samples, K)
        means, stds, errs = [], [], []
        for i in range(K):
            p1 = np.concatenate([folds[j] for j in range(K) if j != i])
            p2 = folds[i]
            if len(p2) == 0:
                break
            sub = self.__class__(p1, mode=self.mode, backend=self.backend,
                                 chunk_size=self.chunk_size,
                                 solver=self.solver, jitter=self.jitter,
                                 **self._extra_kwargs)
            est, _ = sub.execute(p2[:, :self.dim], N=N, variogram=variogram)
            e = p2[:, self.dim] - est
            means.append(float(np.abs(e).mean()))
            stds.append(float(np.abs(e).std()))
            errs.append(e)
        return means, stds, errs

    crossValidateKFold = cross_validate_kfold


class IDW(_Base):
    """Inverse distance weighting; ``execute(points, N=8, alpha=2) -> values``."""

    _kind = "idw"

    def __init__(self, *a, alpha: float = 2.0, **kw):
        super().__init__(*a, **kw)
        self._alpha = float(alpha)
        self._extra_kwargs = dict(alpha=self._alpha)

    def execute(self, points, N=8, alpha=None, **kw):
        if alpha is not None:
            self._alpha = float(alpha)
            self._extra_kwargs = dict(alpha=self._alpha)
        K, g, v, nbd, _ = self._arrays(points, N, None)
        return self._solve((nbd, v), "idw")

    def cross_validate(self, N=8, alpha=None):
        if alpha is not None:
            self._alpha = float(alpha)
        N = int(min(N, self.samples.shape[0] - 1))
        X = self.samples[:, :self.dim]
        nbd, nb_idx = self._tree.query(X, k=N + 1, eps=0.0)
        nbd, nb_idx = np.atleast_2d(nbd[:, 1:]), np.atleast_2d(nb_idx[:, 1:])
        est = self._solve((nbd, self.samples[nb_idx, self.dim]), "idw")
        err = est - self.samples[:, self.dim]
        a = np.abs(err)
        return float(a.mean()), float(a.std()), err

    def cross_validate_kfold(self, K=10, N=8, alpha=None):
        if alpha is not None:
            self._alpha = float(alpha)
            self._extra_kwargs = dict(alpha=self._alpha)
        return super().cross_validate_kfold(K, N, None)


class OK(_Base):
    """Ordinary kriging; ``execute(points, N=8, variogram=None) -> (values, variance)``."""

    _kind = "ok"

    def execute(self, points, N=8, variogram=None, **kw):
        K, g, v, _, _ = self._arrays(points, N, variogram)
        return self._solve((K, g, v), "ok")


class SK(_Base):
    """Simple kriging; the neighborhood mean is used as the known global mean."""

    _kind = "sk"

    def execute(self, points, N=8, variogram=None, **kw):
        K, g, v, _, _ = self._arrays(points, N, variogram)
        return self._solve((K, g, v), "sk")


# Aliases for the JAX-based interpolators.
JAXIDW, JAXOK, JAXSK = IDW, OK, SK


def interpolate(samples, points, method: str = "ok", N: int = 8,
                variogram=None, alpha: float = 2.0, **kw):
    """One-shot interpolation shortcut. ``method`` is ``idw`` / ``ok`` / ``sk``."""
    cls = {"idw": IDW, "ok": OK, "sk": SK}[str(method).lower()]
    obj = cls(samples, **kw)
    if method.lower() == "idw":
        return obj.execute(points, N=N, alpha=alpha)
    return obj.execute(points, N=N, variogram=variogram)
