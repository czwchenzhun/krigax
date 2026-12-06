# -*- coding: utf-8 -*-
"""General geometry and array utilities (dual JAX / NumPy backend).

Point pairs are built by a single broadcast rather than Python loops, avoiding
O(n²) Python calls. The numerical convention is unchanged.
"""
from __future__ import annotations

from typing import Tuple
import numpy as np

__all__ = [
    "h2", "h", "ha", "calc_hv", "calc_hav", "calc_hav_by_vecs",
    "calc_vecs", "kfold_split", "as_samples",
]


def h2(p1, p2):
    """Squared Euclidean distance, with the last dimension as the coordinate dimension."""
    d = np.subtract(np.asarray(p1), np.asarray(p2))
    return np.sum(d * d, axis=-1)


def h(p1, p2):
    """Euclidean distance."""
    return np.sqrt(h2(p1, p2))


def ha(p1, p2):
    """Return ``(distance, angle)``, with angles folded into ``[0, pi)`` (2D)."""
    d = np.subtract(np.asarray(p1, dtype=float), np.asarray(p2, dtype=float))
    dist = np.sqrt(np.sum(d * d, axis=-1))
    ang = np.arctan2(d[..., 1], d[..., 0])
    ang = np.where(ang < 0, ang + np.pi, ang)
    return dist, ang


def calc_vecs(coords, include_self: bool = False, repeat: bool = True):
    """Coordinate-difference vectors between point pairs.

    Parameters
    ----------
    coords : (n, d)
    include_self : whether to keep self-pairs (with zero difference).
    repeat : True returns all ordered pairs ``(n², d)``; False returns only the upper triangle ``(n(n-1)/2, d)``.

    The output follows the ``(m, d)`` pair convention; broadcasting replaces explicit loops.
    """
    a = np.asarray(coords, dtype=float)
    n = a.shape[0]
    if not repeat:
        i, j = np.triu_indices(n, k=1)
        return a[j] - a[i]
    d = a[None, :, :] - a[:, None, :]
    if include_self:
        return d.reshape(n * n, a.shape[1])
    mask = ~np.eye(n, dtype=bool)
    return d[mask]


def _pair_values(values):
    v = np.asarray(values, dtype=float)
    n = v.shape[0]
    i, j = np.triu_indices(n, k=1)
    return 0.5 * (v[j] - v[i]) ** 2, (i, j)


def calc_hv(data, dim: int = 2, attrib_col: int | None = None):
    """Semivariance cloud ``(n(n-1)/2, 2)``: ``[distance, semivariance]``.

    float64 is used to avoid accumulated error in kriging variance.
    """
    a = np.asarray(data, dtype=float)
    col = a.shape[1] - 1 if attrib_col is None else attrib_col
    semivar, (i, j) = _pair_values(a[:, col])
    dist = np.linalg.norm(a[j, :dim] - a[i, :dim], axis=1)
    return np.column_stack([dist, semivar])


def calc_hav(data, attrib_col: int | None = None):
    """``(n(n-1)/2, 3)``: ``[distance, angle, semivariance]`` (2D)."""
    a = np.asarray(data, dtype=float)
    col = a.shape[1] - 1 if attrib_col is None else attrib_col
    semivar, (i, j) = _pair_values(a[:, col])
    d = a[j, :2] - a[i, :2]
    dist = np.linalg.norm(d, axis=1)
    ang = np.arctan2(d[:, 1], d[:, 0])
    ang = np.where(ang < 0, ang + np.pi, ang)
    return np.column_stack([dist, ang, semivar])


def calc_hav_by_vecs(vecs):
    """Derive ``[distance, angle, semivariance]`` from difference vectors ``(m, 3) = [dx, dy, dz_value]``."""
    v = np.asarray(vecs, dtype=float)
    dist = np.linalg.norm(v[:, :2], axis=1)
    ang = np.arctan2(v[:, 1], v[:, 0])
    ang = np.where(ang < 0, ang + np.pi, ang)
    return np.column_stack([dist, ang, 0.5 * v[:, 2] ** 2])


def kfold_split(a, k: int):
    """Split the first dimension into k folds of near-equal size."""
    a = np.asarray(a)
    size = a.shape[0]
    step = size // k + (1 if size % k else 0)
    out = []
    for i in range(k):
        begin, end = int(i * step), int((i + 1) * step)
        out.append(a[begin:] if i == k - 1 else a[begin:end])
    return out


def as_samples(coords, values=None, value=None, mode=None) -> Tuple[np.ndarray, int]:
    """Normalize ``(coords, values)`` or ``samples`` into ``(n, d+1)`` and dimensionality d.

    ``samples`` must have the attribute column as its last column.
    """
    if values is None and value is None:
        s = np.asarray(coords, dtype=float)
        if s.ndim != 2 or s.shape[1] < 3:
            raise ValueError("samples must be (n, d+1); last column is the value")
        dim = s.shape[1] - 1 if mode is None else (3 if str(mode).lower() == "3d" else 2)
        return s, dim
    X = np.asarray(coords, dtype=float)
    z = np.asarray(values if values is not None else value, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != z.size:
        raise ValueError("coords must be (n, d) and values (n,)")
    return np.column_stack([X, z]), X.shape[1]


def disjoint_split(coords, values, frac: float = 0.25, seed: int = 11):
    """Split a regular gridded field into **disjoint** conditioning and evaluation points (the paper's evaluation protocol).

    Conditioning points are sampled randomly at a fraction ``frac``; evaluation points are taken from a
    subgrid with alternating rows and columns, then conditioning points are removed. The evaluation set
    and the calibration set are strictly disjoint, which is a prerequisite for independent accuracy
    assessment.
    """
    z = np.asarray(values, dtype=float)
    X = np.asarray(coords, dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=int(frac * n), replace=False)
    rest = np.setdiff1d(np.arange(n), idx)
    return X[idx], z[idx], X[rest], z[rest]
