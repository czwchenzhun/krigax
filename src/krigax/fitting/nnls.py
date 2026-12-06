# -*- coding: utf-8 -*-
"""Non-negative least squares variogram fitting (NNLS, globally optimal).

Only applies to models that are **linear** in the weights: ``ShapiroBothaModel``, ``PointMassModel``.
For these models the design matrix ``B`` satisfies ``gamma = coef @ B`` with ``coef >= 0``,
so the L2-weighted fit is a convex problem and ``scipy.optimize.nnls`` gives the global optimum,
with no risk of "the optimizer failed to converge" or "an unfair starting point".
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

__all__ = ["fit_nnls"]


def fit_nnls(model, prob, stride: int = 1, seed: int = 0,
             max_rows: int | None = None):
    """Weighted NNLS. Returns ``(params, info)``.

    ``stride`` regularly subsamples the lag grid (a subset is used for fitting, **all lags are still used for evaluation**)
    to speed up cases with many atoms; ``max_rows`` randomly limits the number of rows.
    """
    d = model.design(np.asarray(prob.dxy))
    B = d[0] if isinstance(d, tuple) else d          # (J+1, *shape)
    spatial = B.shape[1:]
    A = B.reshape(B.shape[0], -1).T                  # (n_lag, J+1)
    w = np.asarray(prob.weights, dtype=np.float64).ravel()
    g = np.asarray(prob.gamma_emp, dtype=np.float64).ravel()
    m = w > 0
    if stride > 1 and len(spatial) >= 2:
        sub = np.zeros(spatial, dtype=bool)
        sub[(slice(None, None, stride), slice(None, None, stride))] = True
        m = m & sub.ravel()
    idx = np.flatnonzero(m)
    if max_rows is not None and idx.size > max_rows:
        idx = np.random.default_rng(seed).choice(idx, size=max_rows, replace=False)
    sw = np.sqrt(w[idx])
    coef, rnorm = nnls(A[idx] * sw[:, None], g[idx] * sw)
    return model.params_from_nnls(coef), dict(
        solver='nnls', n_rows=int(idx.size), n_columns=int(A.shape[1]),
        rnorm=float(rnorm), stride=int(stride), max_rows=max_rows)
