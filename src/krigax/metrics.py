# -*- coding: utf-8 -*-
"""Evaluation metrics"""
from __future__ import annotations
import numpy as np


def rmse(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def ss(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def variogram_reproduction(gamma_emp, gamma_mod, weights):
    """Weighted RMSE and relative bias"""
    r = np.asarray(gamma_mod) - np.asarray(gamma_emp)
    w = np.asarray(weights)
    return dict(wrmse=float(np.sqrt(np.sum(w * r * r))),
                bias=float(np.sum(w * r)),
                rel=float(np.sqrt(np.sum(w * r * r) / np.sum(w * np.asarray(gamma_emp) ** 2))))


def coverage(sims, truth, level=0.9):
    """Empirical coverage of conditional simulations"""
    lo = np.quantile(sims, (1 - level) / 2, axis=0)
    hi = np.quantile(sims, 1 - (1 - level) / 2, axis=0)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def crps_ensemble(sims, truth):
    """CRPS (using the O(m^2) definition for small ensemble sizes)"""
    m = sims.shape[0]
    term1 = np.mean(np.abs(sims - truth[None, :]), axis=0)
    d = np.abs(sims[:, None, :] - sims[None, :, :])
    term2 = 0.5 * np.mean(d, axis=(0, 1))
    return float(np.mean(term1 - term2))


def spread(sims):
    """Mean standard deviation across the ensemble (a measure of uncertainty magnitude)"""
    return float(np.mean(np.std(sims, axis=0)))


def wasserstein1(sims, truth):
    """Average 1-Wasserstein distance along the nodes (requires sorting)"""
    s = np.sort(sims, axis=0)
    m = s.shape[0]
    q = (np.arange(m) + 0.5) / m
    # Empirical distribution vs. a single point
    return float(np.mean(np.abs(s - truth[None, :]) * (1.0 / m)))
