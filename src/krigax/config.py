# -*- coding: utf-8 -*-
"""Runtime configuration: precision, backend, and default neighborhood size.

Importing ``krigax`` **does not** modify the host's global ``jax_enable_x64`` configuration. Having the library
rewrite global precision at ``import`` time is an implicit side effect: it silently changes the numerical
results of other code in the same process (including reproduction experiments archived under float32), and already-jitted
functions are not recompiled.

For float64, choose according to the entry point:

* **Low-level API** (``models`` / ``variogram`` / ``fitting`` / ``kriging``):
  keep the host default precision; call :func:`enable_x64` explicitly when needed.
* **High-level** :class:`krigax.Krigax`: automatically enabled at instance creation according to the
  ``KRIGAX_X64`` environment variable (default ``1``); can be disabled with ``KRIGAX_X64=0``.

The paper reproduction package uses only the low-level API, so it follows the host default precision and is bit-for-bit identical to the archived results.
"""
from __future__ import annotations

import os
import jax

X64_DEFAULT = os.environ.get("KRIGAX_X64", "1") != "0"


def enable_x64(enabled: bool = True) -> bool:
    """Enable/disable 64-bit floating point in JAX. Returns the state after the change."""
    jax.config.update("jax_enable_x64", bool(enabled))
    return bool(jax.config.read("jax_enable_x64"))


def x64_enabled() -> bool:
    """Whether 64-bit floating point is currently enabled."""
    return bool(jax.config.read("jax_enable_x64"))


# Default budgets for paper reproduction. These are "default values", not constraints of the methods themselves.
DEFAULT_NEIGHBORS = 24
DEFAULT_LOOCV_POINTS = 600
DEFAULT_ALPHA = 0.7
