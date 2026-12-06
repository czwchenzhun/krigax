# -*- coding: utf-8 -*-
"""Classical variogram models (pure JAX, jit / vmap / differentiable).

The five models use a standard parameterization: ``a`` is the "effective range",
with ``4a/7`` used by the Gaussian and
``a/3`` by the exponential as the scale parameter, while the spherical model reaches its sill at ``h>a``. A Matérn
family is added as well, parameterized as ``gamma(h) = C * (1 - rho_nu(h)) + C0``.

All functions accept a scalar or array ``h`` and return an array of the same shape.
"""
from __future__ import annotations

from typing import Callable, Sequence
import numpy as np
import jax.numpy as jnp

__all__ = [
    "linear", "power", "gaussian", "exponent", "spherical", "matern",
    "VARIORAM_MODELS", "VARIORAM_MODEL_MAP", "get_model", "n_params_of",
    "initial_guess", "parameter_bounds", "IsotropicVariogram", "NestedVariogram",
]

EPS = 1e-12


def linear(h, slope, c0):
    return slope * h + c0


def power(h, scale, exp, c0):
    return scale * (jnp.maximum(h, EPS) ** exp) + c0


def gaussian(h, C, a, c0):
    return C * (1.0 - jnp.exp(-(h ** 2.0) / (a * 4.0 / 7.0) ** 2.0)) + c0


def exponent(h, C, a, c0):
    return C * (1.0 - jnp.exp(-h / (a / 3.0))) + c0


def spherical(h, C, a, c0):
    r = jnp.minimum(h / a, 1.0)
    return C * (1.5 * r - 0.5 * r ** 3.0) + c0


def matern(h, C, a, c0, nu=1.5):
    """Matérn variogram; ``nu in {0.5, 1.5, 2.5, inf}``, with ``a`` the correlation length."""
    hh = jnp.maximum(h, EPS)
    if nu == 0.5:
        rho = jnp.exp(-hh / a)
    elif nu == 1.5:
        t = jnp.sqrt(3.0) * hh / a
        rho = (1.0 + t) * jnp.exp(-t)
    elif nu == 2.5:
        t = jnp.sqrt(5.0) * hh / a
        rho = (1.0 + t + t ** 2 / 3.0) * jnp.exp(-t)
    elif nu == float("inf") or nu == "gau":
        rho = jnp.exp(-0.5 * (hh / a) ** 2)
    else:
        raise ValueError("nu must be in {0.5, 1.5, 2.5, 'gau'}")
    return C * (1.0 - rho) + c0


#: name -> (function, parameter names). The fitter's initial values / bounds are generated from the parameter names.
VARIORAM_MODELS = {
    "linear": (linear, ("slope", "c0")),
    "power": (power, ("scale", "exp", "c0")),
    "gaussian": (gaussian, ("C", "a", "c0")),
    "exponent": (exponent, ("C", "a", "c0")),
    "spherical": (spherical, ("C", "a", "c0")),
    "matern": (matern, ("C", "a", "c0")),
}

# Alternative spelling for the public API
VARIORAM_MODEL_MAP = {k: v[0] for k, v in VARIORAM_MODELS.items()}
VariogramModelMap = VARIORAM_MODEL_MAP


def get_model(name: str) -> Callable:
    key = str(name).lower()
    if key not in VARIORAM_MODELS:
        raise KeyError("unknown variogram model %r; available: %s"
                       % (name, sorted(VARIORAM_MODELS)))
    return VARIORAM_MODELS[key][0]


def n_params_of(name: str) -> int:
    return len(VARIORAM_MODELS[str(name).lower()][1])


def initial_guess(h, y, name: str):
    """Provide least-squares initial values for each model."""
    h = np.asarray(h, float)
    y = np.asarray(y, float)
    dh = max(float(h.max() - h.min()), EPS)
    key = str(name).lower()
    if key == "linear":
        return np.array([(y.max() - y.min()) / 2 / dh, y.min()])
    if key == "power":
        return np.array([(y.max() - y.min()) / dh, 1.0, y.min()])
    return np.array([(y.max() - y.min()) / 2, 0.5 * h.max(), y.min()])


def parameter_bounds(h, y, name: str):
    """Return ``(lower, upper)`` with lower bounds relaxed to 0."""
    h = np.asarray(h, float)
    y = np.asarray(y, float)
    dh = max(float(h.max() - h.min()), EPS)
    ymax = max(float(y.max()), EPS)
    key = str(name).lower()
    if key == "linear":
        return (np.array([0.0, 0.0]), np.array([np.inf, ymax]))
    if key == "power":
        return (np.array([0.0, 1e-3, 0.0]), np.array([np.inf, 1.999, ymax]))
    return (np.array([0.0, 0.0, 0.0]), np.array([ymax, h.max(), ymax]))


class IsotropicVariogram:
    """Variogram object evaluated on **distances**.

    ``__call__(h)`` accepts a scalar or a distance array of arbitrary shape (no shape guessing);
    for ``(..., d)`` lag vectors use :meth:`from_vectors`.
    """

    def __init__(self, name: str, params: Sequence[float], nu: float = 1.5):
        self.name = str(name).lower()
        self.params = np.asarray(params, dtype=float)
        self.nu = nu
        self.fn = get_model(self.name)
        self.expects_vectors = False

    def __call__(self, x):
        args = list(self.params)
        if self.name == "matern":
            args.append(self.nu)
        return self.fn(jnp.asarray(x), *args)

    def from_vectors(self, vecs):
        """Take the magnitude of ``(..., d)`` lag vectors before evaluating."""
        return self(jnp.linalg.norm(jnp.asarray(vecs), axis=-1))

    def describe(self):
        return dict(model=self.name, params=self.params.tolist(),
                    names=VARIORAM_MODELS[self.name][1])


class NestedVariogram:
    """One-dimensional variograms stacked along several directions (zonal anisotropy).

    ``gamma(vec) = sum_i gamma_i(|vec · u_i|)``. Accepts ``(..., d)`` lag vectors,
    so the kriging layer must pass vectors rather than distances; ``expects_vectors=True`` is used for dispatching.
    """

    def __init__(self, variograms: Sequence[Callable], unit_vectors):
        self.variograms = list(variograms)
        self.unit_vectors = np.asarray(unit_vectors, dtype=float)
        if self.unit_vectors.ndim == 1:
            self.unit_vectors = self.unit_vectors[None, :]
        self.expects_vectors = True
        self.name = "nested(%d)" % len(self.variograms)

    def __call__(self, vec):
        v = jnp.asarray(vec)
        total = jnp.zeros(v.shape[:-1], dtype=v.dtype)
        for fn, u in zip(self.variograms, self.unit_vectors):
            proj = jnp.abs(jnp.tensordot(v, jnp.asarray(u), axes=([-1], [0])))
            total = total + jnp.asarray(fn(proj))
        return total

    def describe(self):
        return dict(model="nested", n_components=len(self.variograms),
                    unit_vectors=self.unit_vectors.tolist())
