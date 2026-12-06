# -*- coding: utf-8 -*-
"""Candidate model selection rules (generic, independent of any specific dataset).

These rules are implemented as first-class citizens in the package for uniform use across protocols.

Rules
----
``bestWLS`` selects by the weighted variogram residual sum of squares (**does not peek at the evaluation set**, default);
``AIC`` / ``BIC`` add a parameter-count penalty to the bestWLS objective, with ``n`` taken as the effective sample size of the weights;
``CV-WLS`` selects by K-fold out-of-fold variogram error;
``oracle`` selects by RMSE at independent evaluation points (**uses evaluation labels; only an upper-bound reference**).

Multiple criteria side by side: the rankings of paired improvement and absolute accuracy may be opposite; the decision always falls back to the
absolute accuracy at independent evaluation points, see :func:`compare_candidates`.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np

__all__ = ["RULES", "select", "compare_candidates"]

RULES = ("bestWLS", "AIC", "BIC", "CV-WLS", "oracle")
DEFAULT_RULE = "bestWLS"


def _num(c, key):
    v = c.get(key, None)
    return float(v) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) \
        else np.inf


def _score(c, rule, n_eff):
    if rule == 'bestWLS':
        return _num(c, 'loss_wls')
    if rule in ('AIC', 'BIC'):
        loss = max(_num(c, 'loss_wls'), 1e-12)
        n = max(float(n_eff), 2.0)
        p = int(c.get('n_params', 1))
        penalty = np.log(n) * p if rule == 'BIC' else 2.0 * p
        return float(n * np.log(loss) + penalty)
    if rule == 'CV-WLS':
        return _num(c, 'cv_wls')
    if rule == 'oracle':
        return _num(c, 'rmse_eval')
    raise KeyError("unknown rule %r; available: %s" % (rule, list(RULES)))


def select(candidates: Sequence[dict], rule: str = DEFAULT_RULE,
           n_eff: float | None = None):
    """Select one candidate record by rule, returning ``(best_record, scores)``.

    Each candidate must contain at least ``loss_wls`` and ``n_params``; ``CV-WLS`` requires ``cv_wls``,
    ``oracle`` requires ``rmse_eval``.
    """
    if not candidates:
        raise ValueError("no candidates")
    rule = 'CV-WLS' if rule.lower() in ('cv', 'cvwls', 'cv-wls') else rule
    if rule not in RULES:
        raise KeyError("unknown rule %r; available: %s" % (rule, list(RULES)))
    def _finite(v):
        return isinstance(v, (int, float, np.floating)) and np.isfinite(v)

    need = {'CV-WLS': 'cv_wls', 'oracle': 'rmse_eval'}.get(rule)
    if need and not any(_finite(c.get(need)) for c in candidates):
        raise ValueError("rule %r needs '%s' on candidates; "
                         "run CV-WLS / provide an independent evaluation set"
                         % (rule, need))
    if n_eff is None:
        n_eff = max(float(c.get('ess_w', 20.0)) for c in candidates)
    scores = [_score(c, rule, n_eff) for c in candidates]
    best = int(np.argmin(scores))
    return candidates[best], dict(zip(range(len(candidates)), scores))


def compare_candidates(candidates: Sequence[dict], baseline_key: str = 'rmse_const'):
    """Report **paired improvement** and **absolute accuracy** side by side, avoiding reporting only one.

    Return a list of records sorted by absolute accuracy in ascending order, with ``paired_improvement``
    and ``absolute_improvement`` attached (relative to a constant-mean prediction).
    """
    out = []
    for c in candidates:
        r = dict(c)
        base = c.get('rmse_baseline', np.nan)
        const = c.get(baseline_key, np.nan)
        r['paired_improvement'] = (100.0 * (float(c['rmse_eval']) - base) /
                                   max(abs(base), 1e-30)
                                   if np.isfinite(base) and base != 0 else np.nan)
        r['absolute_improvement'] = (100.0 * (float(c['rmse_eval']) - const) /
                                     max(abs(const), 1e-30)
                                     if np.isfinite(const) and const != 0 else np.nan)
        out.append(r)
    return sorted(out, key=lambda x: x.get('rmse_eval', np.inf))
