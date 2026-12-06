# -*- coding: utf-8 -*-
"""Empirical variogram estimation and variogram-model fitting.

Boolean masks and ``np.bincount`` compute all direction and lag bins at once
instead of looping over each direction × each lag bin. The numerical conventions
(direction sectors, bandwidth, lag tolerance, fit initial values and bounds) are
unchanged.
"""
from __future__ import annotations

from typing import Callable, Sequence
import numpy as np
from scipy.optimize import least_squares

from .classical import (VARIORAM_MODELS, get_model, initial_guess,
                        parameter_bounds, IsotropicVariogram, NestedVariogram)
from ..utils import calc_vecs

__all__ = [
    "residual", "VariogramBuilder", "NestVariogram", "search_lags",
    "search2d", "search3d", "calculate_omnidirectional_variogram",
    "calculate_default_variogram", "calculate_default_variogram_2d",
    "calculate_default_variogram_3d", "empirical_curve",
]

EPS = 1e-16


def residual(params, x, y, variogram_function, squared: bool = True):
    """Fit residual; ``squared=True`` returns squared residuals."""
    err = variogram_function(np.asarray(x, float), *params) - np.asarray(y, float)
    return err ** 2 if squared else err


class VariogramBuilder:
    """Fit a classical variogram model to ``(lag, semivariance)`` scatter points."""

    def __init__(self, lags, model: str = "spherical", loss: str = "huber",
                 squared_residual: bool = True, nu: float = 1.5,
                 max_nfev: int = 200, jac: str | None = "2-point"):
        lags = np.asarray(lags, dtype=float)
        if lags.ndim != 2 or lags.shape[1] != 2:
            raise ValueError("lags must be (n, 2) = [distance, semivariance]")
        self.model = str(model).lower()
        self.lags = lags
        self.nu = nu
        self.fn = get_model(self.model)
        x0 = initial_guess(lags[:, 0], lags[:, 1], self.model)
        lo, hi = parameter_bounds(lags[:, 0], lags[:, 1], self.model)

        def fun(p):
            args = list(p) + ([nu] if self.model == "matern" else [])
            return residual(args, lags[:, 0], lags[:, 1], self.fn,
                            squared=squared_residual)

        res = least_squares(fun, x0, bounds=(lo, hi), loss=loss, jac=jac,
                            max_nfev=max_nfev)
        self.params = res.x
        self.result = res
        self.mae = float(np.mean(np.abs(res.fun)))

    def get_variogram(self) -> IsotropicVariogram:
        """Return a callable, serializable variogram object."""
        p = list(self.params)
        kw = dict(nu=self.nu) if self.model == "matern" else {}
        return IsotropicVariogram(self.model, p, **kw)

    # Aliases for the public API
    getVariogram = get_variogram

    def show_variogram(self, axes=None):
        """Plot the empirical points and fitted curve (optional matplotlib dependency)."""
        import matplotlib.pyplot as plt
        if axes is None:
            _, axes = plt.subplots()
        v = self.get_variogram()
        axes.scatter(self.lags[:, 0], self.lags[:, 1], alpha=0.5)
        xmax = float(np.max(self.lags[:, 0]))
        xs = np.linspace(0, xmax, 200)
        axes.plot(xs, np.asarray(v(xs)), color="red", alpha=0.7, label=self.model)
        axes.legend()
        return axes

    showVariogram = show_variogram

    def describe(self):
        return dict(model=self.model, parameters=self.params.tolist(),
                    parameter_names=VARIORAM_MODELS[self.model][1],
                    mae=self.mae, n_lags=len(self.lags))


#: Alias for the public API
NestVariogram = NestedVariogram


def search_lags(vecs, semivar, lag_num: int, lag_interval: float,
                lag_tol: float, unit_vector, angle_tol: float,
                band_width: float):
    """Filter point pairs by direction cone + bandwidth + lag bin, returning ``(mean_lags, raw_lags)``.

    Returns ``mean_lags``, a list of ``[mean_distance, mean_semivariance]``
    for each bin.
    """
    vecs = np.asarray(vecs, dtype=float)
    semivar = np.asarray(semivar, dtype=float).ravel()
    u = np.asarray(unit_vector, dtype=float)
    u = u / max(np.linalg.norm(u), EPS)
    norms = np.linalg.norm(vecs, axis=1) + EPS
    cosang = np.clip((vecs @ u) / norms, -1.0, 1.0)
    theta = np.arccos(cosang)
    theta = np.where(theta > np.pi / 2, np.pi - theta, theta)
    bands = norms * np.sin(theta)
    keep = (theta <= angle_tol) & (bands <= band_width)
    norms, semivar = norms[keep], semivar[keep]

    centers = lag_interval * np.arange(1, lag_num + 1)
    # Assign each distance to its nearest lag center; overlapping bins go to the first
    dist_to_centers = np.abs(norms[:, None] - centers[None, :])
    which = np.argmin(dist_to_centers, axis=1)
    inside = dist_to_centers[np.arange(len(norms)), which] < lag_tol
    which, norms, semivar = which[inside], norms[inside], semivar[inside]

    mean_lags, raw_lags = [], []
    cnt = np.bincount(which, minlength=lag_num)
    sum_h = np.bincount(which, weights=norms, minlength=lag_num)
    sum_g = np.bincount(which, weights=semivar, minlength=lag_num)
    for j in range(lag_num):
        sel = which == j
        raw_lags.append([[float(a), float(b)] for a, b in
                         zip(norms[sel], semivar[sel])])
        if cnt[j] > 0:
            mean_lags.append([sum_h[j] / cnt[j], sum_g[j] / cnt[j]])
    return mean_lags, raw_lags


def search2d(vecs, semivar, lag_num, lag_interval, lag_tol,
             angle, angle_tol, band_width):
    u = np.array([np.cos(angle), np.sin(angle)])
    return search_lags(vecs, semivar, lag_num, lag_interval, lag_tol,
                       u, angle_tol, band_width)


def search3d(vecs, semivar, lag_num, lag_interval, lag_tol,
             azimuth, dip, angle_tol, band_width):
    u = np.array([np.cos(azimuth) * np.cos(dip),
                  np.sin(azimuth) * np.cos(dip), np.sin(dip)])
    return search_lags(vecs, semivar, lag_num, lag_interval, lag_tol,
                       u, angle_tol, band_width)


def _pair_cloud(samples, dim: int):
    """Upper-triangular point pairs: return ``(lag_vectors (m,d), semivariance (m,))``."""
    s = np.asarray(samples, dtype=float)
    v = calc_vecs(s, repeat=False)          # (m, d+1), last column is the value difference
    return v[:, :dim], 0.5 * v[:, dim] ** 2


def calculate_omnidirectional_variogram(samples, dim: int = 2,
                                        partition_num=8, least_pair_num=10,
                                        lag_num=20, lag_interval=None,
                                        lag_tol=None, band_width=None,
                                        model: str | None = None,
                                        min_pairs: int = 3):
    """Fit each direction separately and stack them into a ``NestedVariogram``.

    For ``dim=2``, ``partition_num`` is an integer (number of azimuth sectors); for ``dim=3`` it may be
    ``(n_azimuth, n_dip)``. ``model=None`` selects, per direction, the classical model with the smallest MAE.
    """
    vecs, semivar = _pair_cloud(samples, dim)
    if dim == 2:
        parts = (partition_num, partition_num) if isinstance(partition_num, int) \
            else tuple(partition_num)
        az_step = np.pi / parts[0]
        az = (np.arange(parts[0]) + 0.5) * az_step
        unit_vectors = np.column_stack([np.cos(az), np.sin(az)])
        theta = np.arctan2(vecs[:, 1], vecs[:, 0])
        theta = np.where(theta < 0, theta + np.pi, theta)
        sector = np.minimum((theta // az_step).astype(int), parts[0] - 1)
    elif dim == 3:
        parts = (partition_num, partition_num) if isinstance(partition_num, int) \
            else tuple(partition_num)
        az_step, dip_step = np.pi / parts[0], np.pi / parts[1]
        azs = (np.arange(parts[0]) + 0.5) * az_step
        dips = (np.arange(parts[1]) + 0.5) * dip_step
        unit_vectors = np.array([[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b),
                                  np.sin(b)] for a in azs for b in dips])
        t1 = np.arctan2(vecs[:, 1], vecs[:, 0])
        t1 = np.where(t1 < 0, t1 + np.pi, t1)
        t2 = np.arctan2(vecs[:, 2], np.linalg.norm(vecs[:, :2], axis=1))
        t2 = np.where(t2 < 0, t2 + np.pi, t2)
        s1 = np.minimum((t1 // az_step).astype(int), parts[0] - 1)
        s2 = np.minimum((t2 // dip_step).astype(int), parts[1] - 1)
        sector = s1 * parts[1] + s2
    else:
        raise ValueError("dim must be 2 or 3")

    norms = np.linalg.norm(vecs, axis=1) + EPS
    band_width = norms.mean() / 2 if band_width is None else band_width
    lag_interval = norms.max() * 0.75 / lag_num if lag_interval is None else lag_interval
    lag_tol = lag_interval / 2 if lag_tol is None else lag_tol

    builders, directions = [], []
    for d, u in enumerate(unit_vectors):
        ang = np.arccos(np.clip((vecs @ u) / norms, -1, 1))
        ang = np.where(ang > np.pi / 2, np.pi - ang, ang)
        bands = norms * np.sin(ang)
        sel = sector == d
        centers = lag_interval * np.arange(1, lag_num + 1)
        lags = []
        for c in centers:
            m = sel & (norms > c - lag_tol) & (norms < c + lag_tol) & (bands < band_width)
            if m.sum() >= min_pairs:
                lags.append([norms[m].mean(), semivar[m].mean()])
        if len(lags) <= least_pair_num:
            continue
        if model is None:
            best = None
            for key in VARIORAM_MODELS:
                try:
                    vb = VariogramBuilder(np.asarray(lags), key)
                except Exception:
                    continue
                if best is None or vb.mae < best.mae:
                    best = vb
        else:
            best = VariogramBuilder(np.asarray(lags), model)
        if best is not None:
            builders.append(best)
            directions.append(u)

    if not builders:
        raise RuntimeError("no direction has enough lag pairs; "
                           "reduce least_pair_num / lag_num or increase band_width")
    nest = NestedVariogram([b.get_variogram() for b in builders],
                           np.asarray(directions))
    return nest, builders


def calculate_default_variogram(samples, model: str = "spherical", dim: int = 2):
    """Default isotropic fit: take the direction cone with the most point pairs, then fit a single model."""
    vecs, semivar = _pair_cloud(samples, dim)
    norms = np.linalg.norm(vecs, axis=1) + EPS
    lag_num = 20
    lag_interval = norms.max() / 2 / lag_num
    lag_tol = lag_interval * 0.5
    band_width = norms.mean() / 2
    if dim == 2:
        portion = np.pi / 8
        ang = np.arctan2(vecs[:, 1], vecs[:, 0])
        ang = np.where(ang < 0, ang + np.pi, ang)
        counts = np.bincount(np.minimum((ang // portion).astype(int), 7), minlength=8)
        idx = int(np.argmax(counts))
        u = np.array([np.cos(portion * idx), np.sin(portion * idx)])
        angle_tol = portion
    else:
        portion = np.pi / 5
        u = np.array([1.0, 0.0, 0.0])
        angle_tol = portion / 2
    lags, _ = search_lags(vecs, semivar, lag_num, lag_interval, lag_tol,
                          u, angle_tol, band_width)
    if len(lags) < 3:
        s = np.asarray(samples, float)
        lags, _ = empirical_curve(s[:, :dim], s[:, dim], n_lags=lag_num)
        lags = np.column_stack(lags)
    return VariogramBuilder(np.asarray(lags), model)


calculate_default_variogram_2d = lambda s, model="spherical": calculate_default_variogram(s, model, 2)
calculate_default_variogram_3d = lambda s, model="spherical": calculate_default_variogram(s, model, 3)


def empirical_curve(coords, values, n_lags: int = 20, max_lag: float | None = None,
                    angle: float | None = None, angle_tol: float = 22.5):
    """Empirical variogram curve of a point cloud (isotropic or with a direction cone), returning ``(lags, counts)``."""
    X = np.asarray(coords, float)
    v = np.asarray(values, float).ravel()
    i, j = np.triu_indices(len(v), k=1)
    d = X[j] - X[i]
    dist = np.linalg.norm(d, axis=1)
    semi = 0.5 * (v[j] - v[i]) ** 2
    if max_lag is None:
        max_lag = 0.5 * dist.max()
    m = (dist > 0) & (dist <= max_lag)
    if angle is not None and X.shape[1] >= 2:
        th = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
        dev = np.abs(((th - angle + 90) % 180) - 90)
        m &= dev <= angle_tol
    edges = np.linspace(0, max_lag, n_lags + 1)
    idx = np.clip(np.digitize(dist[m], edges) - 1, 0, n_lags - 1)
    cnt = np.bincount(idx, minlength=n_lags)
    sh = np.bincount(idx, weights=dist[m], minlength=n_lags)
    sg = np.bincount(idx, weights=semi[m], minlength=n_lags)
    ok = cnt > 0
    lags = np.column_stack([sh[ok] / cnt[ok], sg[ok] / cnt[ok]])
    return lags, cnt[ok]
