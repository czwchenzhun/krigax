# -*- coding: utf-8 -*-
"""JAX batched interpolation kernels.

``jax.jit + jax.vmap`` stacks the kriging systems of each prediction point
into a batch and executes them without a TensorFlow / Keras dependency:

===========================  ==========================================
Kernel operation              krigax (JAX)
===========================  ==========================================
matrix inversion              ``jnp.linalg.solve`` / ``pinv``
mean / sum                    ``jnp.mean`` / ``jnp.sum``
weighted products             ``jnp.einsum`` / ``jnp.sum``
batched execution             :func:`run_batched` (jit + chunking)
===========================  ==========================================

Numerical conventions use variogram-form systems, a zeroed diagonal,
simple kriging with the neighborhood mean filling ``1-sum(lambda)``, and
variance taken as ``lambda . gamma0``.
"""
from __future__ import annotations

from functools import partial
from typing import Callable, Sequence
import numpy as np
import jax
import jax.numpy as jnp

__all__ = ["idw_batch", "sk_batch", "ok_batch", "run_batched",
           "assemble_ok", "assemble_sk", "solve_system",
           "idw_model", "sk_model", "ok_model", "IDWModel", "SKModel", "OKModel"]


def solve_system(A, b, solver: str = "solve", jitter: float = 0.0):
    """Batch solve ``A x = b``; ``A (m,k,k)``, ``b (m,k)``.

    ``solver='solve'`` uses Cholesky/LU (fast); ``'pinv'`` uses the pseudo-inverse
    (robust to singular matrices); ``jitter`` adds a small regularization to the diagonal.
    """
    A = jnp.asarray(A)
    b = jnp.asarray(b)
    if jitter > 0:
        k = A.shape[-1]
        A = A + jitter * jnp.eye(k, dtype=A.dtype)
    if solver == "pinv":
        return jnp.einsum('...ij,...j->...i', jnp.linalg.pinv(A), b)
    if solver != "solve":
        raise ValueError("solver must be 'solve' or 'pinv'")
    return jnp.linalg.solve(A, b[..., None])[..., 0]


def idw_batch(distances, values, alpha: float = 2.0):
    """Batched IDW. ``distances (m,k)``, ``values (m,k)`` -> ``(m,)``."""
    h = jnp.asarray(distances)
    v = jnp.asarray(values)
    inv = 1.0 / (h ** alpha + 1e-8)
    w = inv / jnp.sum(inv, axis=-1, keepdims=True)
    return jnp.sum(w * v, axis=-1)


def sk_batch(kmat, mvec, values, solver="solve", jitter=0.0):
    """Batched simple kriging (variogram form). Returns ``(estimate, sigma)``.

    ``kmat (m,k,k)`` semivariance matrix between neighbors (diagonal should be 0),
    ``mvec (m,k)`` semivariances from neighbors to the target, ``values (m,k)`` neighbor values.
    """
    K = jnp.asarray(kmat)
    g0 = jnp.asarray(mvec)
    v = jnp.asarray(values)
    lam = solve_system(K, g0, solver=solver, jitter=jitter)
    mean = jnp.mean(v, axis=-1)
    est = jnp.sum(lam * v, axis=-1) + mean * (1.0 - jnp.sum(lam, axis=-1))
    sigma = jnp.sum(lam * g0, axis=-1)
    return est, sigma


def ok_batch(kmat, mvec, values, solver="solve", jitter=0.0):
    """Batched ordinary kriging (augmented variogram-form system).

    ``kmat (m,k+1,k+1)``: the upper-left k×k block holds neighbor semivariances, the last row/column is 1, ``[k,k]=0``;
    ``mvec (m,k+1)``: the first k entries are semivariances and the last is 1; ``values (m,k)``.
    """
    A = jnp.asarray(kmat)
    b = jnp.asarray(mvec)
    v = jnp.asarray(values)
    lam = solve_system(A, b, solver=solver, jitter=jitter)
    est = jnp.sum(lam[..., :-1] * v, axis=-1)
    sigma = jnp.sum(lam * b, axis=-1)
    return est, sigma


def assemble_ok(kmat_nn, mvec_n, n: int | None = None):
    """Assemble the ordinary kriging augmented matrix and right-hand side from ``(m,k,k)`` / ``(m,k)``."""
    K = jnp.asarray(kmat_nn)
    g = jnp.asarray(mvec_n)
    m, k = g.shape
    A = jnp.ones((m, k + 1, k + 1), dtype=K.dtype)
    A = A.at[:, :k, :k].set(K)
    A = A.at[:, k, k].set(0.0)
    b = jnp.ones((m, k + 1), dtype=g.dtype)
    b = b.at[:, :k].set(g)
    return A, b


def assemble_sk(kmat_nn):
    """Zero the diagonal of the inter-neighbor semivariance matrix."""
    K = jnp.asarray(kmat_nn)
    k = K.shape[-1]
    return K * (1.0 - jnp.eye(k, dtype=K.dtype))


@partial(jax.jit, static_argnames=("alpha",))
def _idw_jit(h, v, alpha):
    return idw_batch(h, v, alpha=alpha)


@partial(jax.jit, static_argnames=("solver", "jitter"))
def _sk_jit(K, g, v, solver, jitter):
    return sk_batch(K, g, v, solver=solver, jitter=jitter)


@partial(jax.jit, static_argnames=("solver", "jitter"))
def _ok_jit(A, b, v, solver, jitter):
    return ok_batch(A, b, v, solver=solver, jitter=jitter)


def idw_model(alpha: float = 2.0):
    """Return a jitted ``(distances, values) -> estimate`` function."""
    return jax.jit(partial(idw_batch, alpha=alpha))


def sk_model(solver: str = "solve", jitter: float = 0.0):
    """Return a jitted ``(kmat, mvec, values) -> (estimate, sigma)``."""
    return jax.jit(partial(sk_batch, solver=solver, jitter=jitter))


def ok_model(solver: str = "solve", jitter: float = 0.0):
    """Return a jitted ``(kmat_aug, mvec_aug, values) -> (estimate, sigma)``."""
    return jax.jit(partial(ok_batch, solver=solver, jitter=jitter))


# Public constructors for the jitted interpolation models
IDWModel, SKModel, OKModel = idw_model, sk_model, ok_model


def run_batched(arrays: Sequence[np.ndarray], kind: str = "ok",
                chunk_size: int = 10000, solver: str = "solve",
                jitter: float = 0.0, alpha: float = 2.0):
    """Execute the jitted batched kernel in chunks, avoiding moving all prediction points into device memory at once.

    Order of ``arrays``:
      * ``kind='idw'`` -> ``(distances, values)``
      * ``kind='sk'``  -> ``(kmat, mvec, values)``
      * ``kind='ok'``  -> ``(kmat_aug, mvec_aug, values)``
    """
    arrs = [np.asarray(a) for a in arrays]
    m = arrs[0].shape[0]
    outs = []
    for s in range(0, m, chunk_size):
        parts = [jnp.asarray(a[s:s + chunk_size]) for a in arrs]
        if kind == "idw":
            out = (_idw_jit(parts[0], parts[1], alpha),)
        elif kind == "sk":
            out = _sk_jit(parts[0], parts[1], parts[2], solver, jitter)
        elif kind == "ok":
            out = _ok_jit(parts[0], parts[1], parts[2], solver, jitter)
        else:
            raise ValueError("kind must be idw / sk / ok")
        outs.append(tuple(np.asarray(o) for o in out))
    if not outs:
        return ()
    return tuple(np.concatenate([o[i] for o in outs]) for i in range(len(outs[0])))
