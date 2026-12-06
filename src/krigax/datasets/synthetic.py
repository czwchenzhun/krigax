# -*- coding: utf-8 -*-
"""General synthetic random field generator.

Only offers the general capability of "generating a Gaussian random field from a given spectral density";
**no fixed paper case names, fixed windows, or dataset-specific kilometer parameters are included**. The
S1–S9 case library in the paper belongs to the experimental layer; see ``docs/ARCHITECTURE.md``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gaussian_field", "anisotropic_spectrum", "gamma_from_spectrum"]


def anisotropic_spectrum(kx, ky, ell_major: float, ell_minor: float,
                         angle: float = 0.0, power: float = 2.0):
    """Elliptical anisotropic power spectrum (Gaussian type). ``ell_*`` are correlation lengths, with units determined by the caller."""
    ca, sa = np.cos(angle), np.sin(angle)
    u = kx * ca + ky * sa
    v = -kx * sa + ky * ca
    q = (u * ell_major) ** 2 + (v * ell_minor) ** 2
    return np.exp(-0.5 * q ** (power / 2.0))


def gaussian_field(n: int, cell: float = 1.0, spectrum=None, seed: int = 0):
    """Generate a periodic Gaussian field from a spectral density via FFT, returning ``(z, kgrid_info)``.

    ``spectrum`` has signature ``(kx, ky) -> S``; the default is an isotropic Gaussian spectrum.
    """
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, d=cell)
    kx, ky = np.meshgrid(2 * np.pi * f, 2 * np.pi * f, indexing="xy")
    if spectrum is None:
        spectrum = lambda a, b: anisotropic_spectrum(a, b, 8 * cell, 8 * cell)
    S = np.asarray(spectrum(kx, ky), dtype=float)
    if np.any(S < -1e-12) or not np.all(np.isfinite(S)):
        raise ValueError("spectrum must be finite and non-negative")
    amp = np.sqrt(np.maximum(S, 0.0)) * (np.random.default_rng(seed + 1).normal(size=S.shape)
                                         + 1j * rng.normal(size=S.shape))
    z = np.real(np.fft.ifft2(amp)) * n * n
    z = (z - z.mean()) / max(z.std(), 1e-12)
    return z, dict(kx=kx, ky=ky, spectrum=S)


def gamma_from_spectrum(S, cell: float):
    """Obtain the theoretical variogram ``gamma = C(0) - C(h)`` from a discrete spectral table."""
    C = np.fft.ifft2(S).real / cell ** 2
    return C[0, 0] - C
