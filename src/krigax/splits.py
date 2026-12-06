# -*- coding: utf-8 -*-
"""Evaluation-set splitting protocol (generic, independent of any specific dataset).

More than five experiment scripts in the paper each copied ``make_split``; here it is unified into a
single seed-injectable function. **Evaluation points and calibration points must be disjoint**;
otherwise the leave-one-out report and the independent accuracy assessment are not comparable.
"""
from __future__ import annotations

import numpy as np

__all__ = ["grid_split", "random_split", "make_split"]


def grid_split(z, cell: float = 1.0, frac: float = 0.25, seed: int = 11,
               stride: int = 2, x0: float = 0.0, y0: float = 0.0):
    """Disjoint split of a regular gridded field (the paper's evaluation protocol).

    Conditioning points are sampled randomly at a fraction ``frac``; evaluation points are taken from a
    subgrid with every ``stride``-th row and column, with grid cells falling among the conditioning
    points removed. Returns ``(X_train, z_train, X_eval, z_eval)``.
    """
    z = np.asarray(z, dtype=np.float64)
    ny, nx = z.shape
    rng = np.random.default_rng(seed)
    flat = rng.choice(ny * nx, size=int(frac * ny * nx), replace=False)
    ti, tj = np.unravel_index(flat, (ny, nx))
    Xtr = np.column_stack([x0 + tj * cell, y0 + ti * cell])
    ztr = z[ti, tj]
    pi, pj = np.mgrid[0:ny:stride, 0:nx:stride]
    pi_f, pj_f = pi.ravel(), pj.ravel()
    keep = ~np.isin(pi_f * nx + pj_f, flat)
    pi_f, pj_f = pi_f[keep], pj_f[keep]
    Xev = np.column_stack([x0 + pj_f * cell, y0 + pi_f * cell])
    return Xtr, ztr, Xev, z[pi_f, pj_f]


def random_split(coords, values, frac: float = 0.25, seed: int = 11):
    """Disjoint random split of arbitrary scattered points."""
    X = np.asarray(coords, dtype=float)
    z = np.asarray(values, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(z))
    n = int(frac * len(z))
    tr, ev = idx[:n], idx[n:]
    return X[tr], z[tr], X[ev], z[ev]


def make_split(z=None, *, coords=None, values=None, cell=1.0, frac=0.25,
               seed=11, stride=2, **kw):
    """Automatic dispatch: 2D gridded fields go to :func:`grid_split`, scattered points to :func:`random_split`."""
    if z is not None:
        return grid_split(z, cell=cell, frac=frac, seed=seed, stride=stride, **kw)
    if coords is None or values is None:
        raise ValueError("provide z (2D field) or (coords, values)")
    return random_split(coords, values, frac=frac, seed=seed)
