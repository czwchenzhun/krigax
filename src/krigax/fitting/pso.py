# -*- coding: utf-8 -*-
"""Nested Matérn structure-number search: gbest PSO + top-3 local refinement in the final generation (memetic PSO).

This fitter accepts only ``VariogramProblem`` and is independent of any dataset, window or output path.
The candidate structure numbers, particle counts, iteration counts and refinement budgets are all supplied by the caller, with no built-in defaults
tied to any particular experiment protocol.

    K in ks (default 2..5), with independent sigma2 / range / angle / ratio per structure and a shared nugget,
    p = 4K + 1. Objective = pure weighted variogram residual sum of squares (same as :func:`krigax.fitting.wls`).

Design highlights
--------
* The objective computes the variograms of all P particles at once (``jit`` + broadcasting), so a PSO swarm
  evaluation is just one forward pass in JAX;
* The K-1 -> K warm start is one-way, giving the conventional side more chances;
* The worst particles are periodically reinitialized to avoid premature locking in high dimensions;
* A standalone PSO run is outperformed by multi-start gradient solutions in high dimensions, so the final generation takes the distinct top-3 particles, refines each with
  ``least_squares`` and selects the best;
* The rule for selecting K is provided by :mod:`krigax.fitting.selection`, defaulting to ``bestWLS``
  (which does not peek at the evaluation set).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp

from ..models import MaternModel, NuggetFloor, nu_ladder
from ..models._core import _bounded
from .wls import wls_least_squares, perturbed_init, wls_objective
from .cv import cv_wls
from .selection import select

__all__ = ["MaternBounds", "decode", "physical_to_params", "params_to_unit",
           "extend_unit", "make_sse_fn", "pso_minimize", "sse_of",
           "fit_nested_pso"]


@dataclass(frozen=True)
class MaternBounds:
    """Box constraints on physical parameters; the PSO [0,1] normalized box and MaternModel's smooth box must agree."""

    var: tuple = (1e-4, 10.0)
    range: tuple = (15.0, 3000.0)
    ratio: tuple = (0.05, 1.0)
    nugget: tuple = (1e-5, 2.0)

    @classmethod
    def from_cell(cls, cell: float, scale: float = 1.0, n_cells: int | None = None):
        hi = 0.5 * n_cells * cell if n_cells else 200.0 * cell
        return cls(var=(1e-4 * scale ** 2, 10.0 * scale ** 2),
                   range=(2.0 * cell, max(hi, 4.0 * cell)),
                   ratio=(0.05, 1.0),
                   nugget=(1e-5 * scale ** 2, 2.0 * scale ** 2))


DEFAULT_BOUNDS = MaternBounds()


def _logit_np(p, lo=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), lo, 1 - lo)
    return np.log(p / (1 - p))


def decode(U, K: int, b: MaternBounds = DEFAULT_BOUNDS):
    """Normalized ``[0,1]`` box (P,4K+1) -> dict of physical parameters (per particle)."""
    U = np.asarray(U, dtype=np.float64)
    s0, a0 = U[:, 0:K], U[:, K:2 * K]
    g0, r0 = U[:, 2 * K:3 * K], U[:, 3 * K:4 * K]
    t0 = U[:, 4 * K]
    return dict(
        sigma2=np.exp(np.log(b.var[0]) + s0 * (np.log(b.var[1]) - np.log(b.var[0]))),
        a=np.exp(np.log(b.range[0]) + a0 * (np.log(b.range[1]) - np.log(b.range[0]))),
        angle=g0 * np.pi,
        ratio=b.ratio[0] + r0 * (b.ratio[1] - b.ratio[0]),
        tau2=np.exp(np.log(b.nugget[0]) + t0 *
                    (np.log(b.nugget[1]) - np.log(b.nugget[0]))))


def physical_to_params(v, K: int, b: MaternBounds = DEFAULT_BOUNDS):
    """Physical parameters of a single particle -> raw pytree for MaternModel."""
    return dict(
        raw_sigma2=jnp.asarray(_logit_np((v['sigma2'] - b.var[0]) /
                                         (b.var[1] - b.var[0]))),
        raw_range=jnp.asarray(_logit_np((v['a'] - b.range[0]) /
                                        (b.range[1] - b.range[0]))),
        angle=jnp.asarray(v['angle']),
        raw_ratio=jnp.asarray(_logit_np((v['ratio'] - b.ratio[0]) /
                                        (b.ratio[1] - b.ratio[0]))),
        raw_tau2=jnp.asarray(_logit_np((v['tau2'] - b.nugget[0]) /
                                       (b.nugget[1] - b.nugget[0]))))


def params_to_unit(p, K: int, b: MaternBounds = DEFAULT_BOUNDS):
    """raw pytree -> normalized box (using an existing solution as a PSO anchor particle)."""
    sig2 = np.asarray(_bounded(p['raw_sigma2'], *b.var))
    aa = np.asarray(_bounded(p['raw_range'], *b.range))
    rat = np.asarray(_bounded(p['raw_ratio'], *b.ratio))
    tau2 = float(np.asarray(_bounded(p['raw_tau2'], *b.nugget)))
    ang = np.asarray(p['angle'])
    u = np.concatenate([
        (np.log(sig2) - np.log(b.var[0])) / (np.log(b.var[1]) - np.log(b.var[0])),
        (np.log(aa) - np.log(b.range[0])) / (np.log(b.range[1]) - np.log(b.range[0])),
        np.mod(ang, np.pi) / np.pi,
        (rat - b.ratio[0]) / (b.ratio[1] - b.ratio[0]),
        [(np.log(tau2) - np.log(b.nugget[0])) /
         (np.log(b.nugget[1]) - np.log(b.nugget[0]))],
    ])
    return np.clip(u, 1e-6, 1 - 1e-6)


def extend_unit(u_prev, k_prev: int, k_new: int, rng):
    """Extend a K-1 solution into one particle for K (new structures start with near-zero variance)."""
    add = k_new - k_prev
    if add <= 0:
        return np.clip(u_prev, 1e-6, 1 - 1e-6)
    s = u_prev[0:k_prev]; a = u_prev[k_prev:2 * k_prev]
    g = u_prev[2 * k_prev:3 * k_prev]; r = u_prev[3 * k_prev:4 * k_prev]
    t = u_prev[4 * k_prev]
    return np.clip(np.concatenate([
        s, rng.uniform(0.0, 0.06, add),
        a, rng.uniform(0.30, 0.80, add),
        g, rng.uniform(0.0, 1.0, add),
        r, rng.uniform(0.30, 0.90, add),
        [t]]), 1e-6, 1 - 1e-6)


def make_sse_fn(prob, K: int, nus, floor: float = 0.0,
                b: MaternBounds = DEFAULT_BOUNDS):
    """Batched PSO fitness: ``U (P,4K+1) -> (P,)`` weighted variogram residual sum of squares.

    Bit-for-bit consistent with ``MaternModel + NuggetFloor.gamma``, but the anisotropic distances of the K structures are
    broadcast all at once, avoiding P Python calls.
    """
    dxy2 = jnp.asarray(prob.dxy).reshape(-1, 2)
    dx, dy = dxy2[:, 0], dxy2[:, 1]
    w = jnp.maximum(jnp.asarray(prob.weights).ravel(), 0.0)
    ge = jnp.asarray(prob.gamma_emp).ravel()

    def rho(hh, aa, nu):
        hh = jnp.maximum(hh, 1e-12)
        if nu == 0.5:
            return jnp.exp(-hh / aa)
        if nu == 1.5:
            t = jnp.sqrt(3.0) * hh / aa
            return (1.0 + t) * jnp.exp(-t)
        if nu == 2.5:
            t = jnp.sqrt(5.0) * hh / aa
            return (1.0 + t + t ** 2 / 3.0) * jnp.exp(-t)
        if nu in ('gau', float('inf')):
            return jnp.exp(-0.5 * (hh / aa) ** 2)
        raise ValueError("unsupported nu %r" % (nu,))

    @jax.jit
    def sse(U):
        s, a = U[:, 0:K], U[:, K:2 * K]
        g, r = U[:, 2 * K:3 * K], U[:, 3 * K:4 * K]
        t = U[:, 4 * K]
        sig2 = jnp.exp(jnp.log(b.var[0]) + s * (np.log(b.var[1]) - np.log(b.var[0])))
        aa = jnp.exp(jnp.log(b.range[0]) + a *
                     (np.log(b.range[1]) - np.log(b.range[0])))
        ang = g * np.pi
        rat = b.ratio[0] + r * (b.ratio[1] - b.ratio[0])
        tau2 = jnp.exp(jnp.log(b.nugget[0]) + t *
                       (np.log(b.nugget[1]) - np.log(b.nugget[0])))
        tot = jnp.zeros((U.shape[0], dx.shape[0]))
        for k in range(K):
            ca = jnp.cos(ang[:, k])[:, None]
            sa = jnp.sin(ang[:, k])[:, None]
            uu = dx[None, :] * ca + dy[None, :] * sa
            vv = -dx[None, :] * sa + dy[None, :] * ca
            hh = jnp.sqrt(uu * uu + (vv / rat[:, k][:, None]) ** 2 + 1e-9)
            tot = tot + sig2[:, k][:, None] * rho(hh, aa[:, k][:, None], nus[k])
        gam = (jnp.sum(sig2, axis=1) + tau2)[:, None] - tot + floor
        return jnp.sum(w[None, :] * (gam - ge[None, :]) ** 2, axis=1)

    return sse


def pso_minimize(sse, K: int, seed: int = 0, n_particles: int = 36,
                 n_iters: int = 220, anchors=None):
    """Standard gbest PSO; returns ``(best_unit, curve, info)``."""
    rng = np.random.default_rng(seed)
    D = 4 * K + 1
    X = rng.uniform(0.02, 0.98, size=(n_particles, D))
    if anchors:
        for i, u in enumerate(anchors[:n_particles]):
            X[i] = np.clip(u, 1e-6, 1 - 1e-6)
    V = rng.uniform(-0.08, 0.08, size=(n_particles, D))
    pb = X.copy()
    fb = np.asarray(sse(jnp.asarray(X)))
    gi = int(np.argmin(fb))
    gb = pb[gi].copy()
    fbest = float(fb[gi])
    curve = [fbest]
    c1, c2 = 1.60, 1.30
    n_reset = max(1, int(0.20 * n_particles))
    n_reinit = 0
    for it in range(n_iters):
        w = 0.9 - 0.5 * it / max(n_iters - 1, 1)
        r1 = rng.random((n_particles, D))
        r2 = rng.random((n_particles, D))
        V = np.clip(w * V + c1 * r1 * (pb - X) + c2 * r2 * (gb[None, :] - X),
                    -0.25, 0.25)
        X = X + V
        if (it + 1) % 25 == 0 and it < n_iters - 1:
            worst = np.argsort(fb)[-n_reset:]
            X[worst] = rng.uniform(0.02, 0.98, size=(n_reset, D))
            V[worst] = rng.uniform(-0.08, 0.08, size=(n_reset, D))
            pb[worst] = X[worst]
            fb[worst] = np.inf
            n_reinit += 1
        hi, lo = X > 1.0, X < 0.0
        X = np.clip(np.where(hi, 2.0 - X, np.where(lo, -X, X)), 1e-6, 1 - 1e-6)
        V = np.where(hi | lo, -0.5 * V, V)
        f = np.asarray(sse(jnp.asarray(X)))
        imp = f < fb
        pb = np.where(imp[:, None], X, pb)
        fb = np.where(imp, f, fb)
        gi = int(np.argmin(fb))
        if float(fb[gi]) < fbest:
            fbest, gb = float(fb[gi]), pb[gi].copy()
        if (it + 1) % 10 == 0 or it == n_iters - 1:
            curve.append(fbest)
    cands = [gb] + [X[i] for i in np.argsort(f)]
    top = []
    for u in cands:
        if all(np.max(np.abs(np.asarray(u) - np.asarray(t))) > 0.02 for t in top):
            top.append(np.asarray(u).tolist())
        if len(top) == 3:
            break
    return gb, curve, dict(particles=n_particles, iters=n_iters,
                           nfev=n_particles * n_iters, best_sse=fbest,
                           anchors=len(anchors or []), n_reinit=n_reinit,
                           curve=curve, top_units=top)


def sse_of(model, params, prob):
    g = jnp.asarray(model.gamma(params, prob.dxy))
    return float(jnp.sum(jnp.maximum(prob.weights, 0.0) *
                         (g - prob.gamma_emp) ** 2))


def fit_nested_pso(prob, ks=(2, 3, 4, 5), *, nus=None, floor: float = 0.0,
                   bounds: MaternBounds | None = None, restarts: int = 2,
                   pso_particles: int = 36, pso_iters: int = 220,
                   max_nfev: int = 180, cv_folds: int = 0,
                   selection: str = "bestWLS", seed: int = 0,
                   verbose: bool = False):
    """Full search over K. Returns ``dict(candidates=..., selected=..., by_rule=...)``.

    Each candidate record contains ``K / model / params / loss_wls / n_params / nus / cv_wls``
    and can be passed directly to :func:`krigax.fitting.select`.
    """
    b = bounds or MaternBounds.from_cell(prob.cell,
                                         scale=float(np.std(np.asarray(prob.z)) or 1.0))
    ks = [int(k) for k in ks]
    candidates, all_fits = [], []
    warm = {}
    for K in ks:
        ladder = tuple(nus[K] if isinstance(nus, dict) else
                       (nus if nus else nu_ladder(K)))
        m = MaternModel(n_comp=K, nus=ladder, per_structure_aniso=True,
                        range_bounds=b.range, ratio_bounds=b.ratio,
                        var_bounds=b.var, nug_bounds=b.nugget)
        mf = NuggetFloor(m, floor) if floor > 0 else m
        sse_fn = make_sse_fn(prob, K, ladder, floor, b)
        local = []
        for r in range(restarts):
            p0 = perturbed_init(m, r)
            p_ls, _ = wls_least_squares(mf, p0, prob, max_nfev=max_nfev)
            local.append(('ls', r, p_ls, wls_objective(mf, p_ls, prob)))

            pso_seed = 8100 + 100 * K + 17 * seed + r
            anchors = [params_to_unit(p0, K, b)]
            if (K - 1) in warm:
                anchors.append(warm[K - 1])
            _, curve, pso_info = pso_minimize(
                sse_fn, K, seed=pso_seed, n_particles=pso_particles,
                n_iters=pso_iters, anchors=anchors)
            for u in pso_info['top_units']:
                v = {k: arr[0] for k, arr in
                     decode(np.asarray(u)[None, :], K, b).items()}
                pj, _ = wls_least_squares(
                    mf, physical_to_params(v, K, b), prob, max_nfev=max_nfev)
                local.append(('pso_ls', r, pj, wls_objective(mf, pj, prob)))
            best_r = min(local[-3:] if len(pso_info['top_units']) else local[-1:],
                         key=lambda q: q[3])
            warm[K] = extend_unit(params_to_unit(best_r[2], K, b),
                                  K, K + 1,
                                  np.random.default_rng(pso_seed + 991))
            all_fits.append(dict(K=K, restart=r, curve=curve,
                                 candidates=[(q[0], q[3]) for q in local[-4:]]))
        _, r_best, p_best, s_best = min(local, key=lambda q: q[3])
        cv = None
        if cv_folds:
            cv = cv_wls(mf, p_best, prob, folds=cv_folds, seed=seed,
                        max_nfev=max_nfev)
        candidates.append(dict(K=K, model=mf, params=p_best, nus=ladder,
                               n_params=4 * K + 1, loss_wls=s_best,
                               cv_wls=cv, ess_w=prob.ess_w,
                               sse=s_best, restart=r_best, solver='pso_ls'))
        if verbose:
            print('  K=%d  WLS=%.6g  cv=%s' % (K, s_best, cv))

    by_rule = {}
    for rule in ('bestWLS', 'AIC', 'BIC', 'CV-WLS', 'oracle'):
        try:
            best, _ = select(candidates, rule)
            by_rule[rule] = int(best['K'])
        except (KeyError, ValueError):
            by_rule[rule] = None       # the quantities required by this rule were not computed (e.g. CV-WLS was not run)
    chosen, _ = select(candidates, selection)
    return dict(candidates=candidates, selected=chosen, by_rule=by_rule,
                fits=all_fits, bounds=b, selection=selection)
