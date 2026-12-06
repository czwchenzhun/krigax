# -*- coding: utf-8 -*-
"""Core of the Bochner spectral representation (two-dimensional).

The idea of nonnegative spectral density parameterization is not original to this package: spectral mixture kernels are from
Wilson & Adams (2013), and nonnegative spectral dictionaries from Shapiro & Botha (1991) and Huang–Hsing–Cressie (2011),
the latter two both isotropic. This module provides the forward operators needed for a
**two-dimensional anisotropic dictionary + joint variogram/prediction calibration**.

Mathematical convention (d=2)
-----------------------------
    C(h) = 1/(2π)^2 ∫ S(k) e^{i k·h} dk ,      S(k) >= 0

Discretization: take an N×N spatial grid with spacing Δh; the k-grid then has Δk = 2π/(NΔh), and

    C(h_n) = (Δk)^2/(2π)^2 · Σ_m S(k_m) e^{i 2π m·n / N}
           = ifft2(S)_n / Δh^2

(derivation: NΔk/(2π) = 1/Δh)

Thus "spectral density -> covariance" is just one ifft2, and as long as S>=0, C is necessarily
discrete positive definite (positive semidefinite) — no additional coupling constraints are needed.

Gibbs suppression
-----------------
This implementation uses a **radial Hann taper in the k domain** (a multiplicative window that keeps S>=0 and hence
positive definiteness), rather than windowing the covariance in the h domain (which would destroy positive definiteness).
The window tapers smoothly to 0 at the Nyquist frequency, suppressing spurious covariance oscillations caused by spectral
truncation. It can be disabled with window='none' for ablation studies.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

TWOPI = 2.0 * jnp.pi


# ---------------------------------------------------------------- Frequency grid
def make_kgrid(N, dh, window='hann', pad_nyq=0.88, taper_start=0.55):
    """Construct the angular wavenumber grid (rad/km)

    Window description: an **outer-band raised-cosine taper** (1 for |k|<taper_start·kcut,
    smoothly decreasing to 0 outward) is used rather than a Hann window over the whole band. This suppresses
    spurious covariance oscillations from Nyquist truncation without sacrificing physically meaningful low-to-mid
    wavenumber energy; and since the window is multiplicative it keeps S>=0,
    thus preserving the positive semidefiniteness of the covariance.

    Returns
    -------
    kx, ky : (N,N) angular wavenumber components   kmag : (N,N) magnitude   kth : (N,N) azimuth
    win    : (N,N) multiplicative window        info : dict
    """
    f = np.fft.fftfreq(N, d=dh)
    k1 = TWOPI * f
    kx, ky = np.meshgrid(k1, k1, indexing='xy')
    kmag = np.hypot(kx, ky)
    kth = np.arctan2(ky, kx)
    knyq = np.pi / dh
    kcut = pad_nyq * knyq

    if window == 'none':
        win = np.ones((N, N), dtype=np.float64)
    else:
        def w1(k):
            t = np.abs(k)
            r = (t - taper_start * kcut) / ((1.0 - taper_start) * kcut)
            r = np.clip(r, 0.0, 1.0)
            return 0.5 * (1.0 + np.cos(np.pi * r))
        if window == 'hann':              # separable 2D taper
            win = w1(kx) * w1(ky)
        elif window == 'hann_radial':     # radial taper
            win = w1(kmag)
        else:
            raise ValueError(window)

    info = dict(N=N, dh=dh, dk=2 * np.pi / (N * dh), kmax=knyq, L=N * dh,
                window=window, kcut=float(kcut), taper_start=taper_start)
    return kx, ky, kmag, kth, win, info


# ---------------------------------------------------------------- Spectrum -> covariance
def spectrum_to_cov(S, dh):
    """C(h) = ifft2(S)/dh^2; index (j,i) corresponds to lag (i*dh, j*dh), with negative lags wrapped periodically"""
    return jnp.fft.ifft2(S).real / (dh * dh)


def cov_lookup(C, dxy, dh):
    """Bilinear interpolation on the covariance lookup table, supporting arbitrary (possibly negative) lag vectors dxy (...,2) in km"""
    N = C.shape[0]
    fi = dxy[..., 0] / dh
    fj = dxy[..., 1] / dh
    i0 = jnp.floor(fi)
    j0 = jnp.floor(fj)
    tx = fi - i0
    ty = fj - j0
    i0 = i0.astype(jnp.int32)
    j0 = j0.astype(jnp.int32)
    i1 = i0 + 1
    j1 = j0 + 1

    def g(ii, jj):
        return C[jnp.mod(jj, N), jnp.mod(ii, N)]

    return ((1 - tx) * (1 - ty) * g(i0, j0) + tx * (1 - ty) * g(i1, j0)
            + (1 - tx) * ty * g(i0, j1) + tx * ty * g(i1, j1))


# ---------------------------------------------------------------- Basis functions
class PolarGaussianBasis:
    """Polar Gaussian "wavepacket" basis in k-space (multiscale, constant Q, and able to express anisotropy at the origin)

    Two kinds of components
    -----------------------
    ring : A ring-shaped energy blob at radius r_s, radial width σ_s = q_s·r_s (constant Q),
           azimuthal width σ_t (rad)
              φ = exp(-½[(|k|-r)^2/σ_s^2 + (Δθ·|k|/(σ_t·r))^2])
    dc   : An anisotropic Gaussian centered at the origin, able to express an "elliptical spectrum" at the origin
              φ = exp(-½[(u/σ1)^2 + (v/σ2)^2]),  where (u,v) are the rotated k components

    With only isotropic DCs one cannot represent spectra that are "very smooth and anisotropic" (e.g. a 200×55 km
    elliptical correlation structure), precisely the scenario where the Matérn baseline can win and the spectral model
    should not lose, so several "thin" DC components must be provided explicitly.

    Nonnegative weighted sums of all λ>=0 form an overcomplete nonnegative frame for S(k).
    """

    DC_SHAPES = ((1.4, 1.4, 1), (1.3, 3.2, None), (1.3, 7.5, None))   # (σ1, σ2)[dk], number of azimuths

    def __init__(self, specs, n_ang=12, sig_t=0.55, kmag=None, kth=None,
                 hole_p=2.0):
        self.specs = specs            # list of (kind, r, s1, s2, na)
        self.n_ang = n_ang
        self.sig_t = sig_t
        self.hole_p = hole_p
        self.thetas = np.linspace(0, np.pi, n_ang, endpoint=False)
        if kmag is not None:
            self._precompute(kmag, kth)

    @classmethod
    def default_lattice(cls, kmax, dk, q=1.65, s_ratio=0.55, max_frac=0.80,
                        n_ang=12, ring_kind='gauss', s_ratios=None):
        """Generate the component table: several DC shapes + a geometric lattice of rings

        s_ratio : Relative radial width σ_r/r of ring atoms (= 1/Q). 0.55 gives broad-band atoms
                  (suited to synthesizing smooth spectra), 0.22 narrow-band atoms (Q≈4.5, able to express thin rings).
        s_ratios : If given (e.g. (0.55, 0.22)), both broad and narrow atoms are placed at each radius,
                  and **Q is left to the nonnegative weights to choose** rather than being a hyperparameter to tune by hand.
                  This is a "multi-Q dictionary" that accommodates both smooth spectra (S1/S3) and thin rings (S5).
        ring_kind : 'gauss' ordinary Gaussian ring; 'hole' a ring atom that is **strictly 0 at k=0**
                  φ ∝ (|k|/r)^p · exp(-½[(|k|-r)/σ]²); only this kind of atom can create a
                  "hole" at the origin, making it essential for expressing the hole effect (ring spectra).
        """
        widths = tuple(s_ratios) if s_ratios else (s_ratio,)
        specs = []
        for (f1, f2, na) in cls.DC_SHAPES:
            specs.append(('dc', 0.0, f1 * dk, f2 * dk, na or n_ang))
        r = max(3.0 * dk, 0.012 * kmax)
        r_top = max_frac * kmax
        while r <= r_top:
            for wr in widths:
                specs.append((ring_kind, r, wr * r, wr * r, n_ang))
            r *= q
        return specs

    def _precompute(self, kmag, kth):
        blocks = []
        self.meta = []
        for (kind, r, s1, s2, na) in self.specs:
            ths = self.thetas if na == self.n_ang else np.linspace(0, np.pi, na, endpoint=False)
            for th in ths:
                if kind == 'dc':
                    c, s = np.cos(th), np.sin(th)
                    u = kmag * np.cos(kth) * c + kmag * np.sin(kth) * s
                    v = -kmag * np.cos(kth) * s + kmag * np.sin(kth) * c
                    phi = np.exp(-0.5 * ((u / s1) ** 2 + (v / s2) ** 2))
                else:
                    dr = (kmag - r) / s1
                    dth = np.angle(np.exp(1j * (kth - th)))
                    dt = dth * kmag / (self.sig_t * r)
                    phi = np.exp(-0.5 * (dr * dr + dt * dt))
                    if kind == 'hole':
                        # Strictly zero at the origin, so nonnegative weighted sums can form a dip near k=0
                        phi = phi * (np.maximum(kmag, 0.0) / r) ** self.hole_p
                blocks.append(phi)
                self.meta.append((kind, float(r), float(th), float(s1)))
        self._phi = np.stack(blocks, axis=0)
        self.M = self._phi.shape[0]
        self.radii = np.array([m[1] for m in self.meta])
        return self._phi

    @property
    def phi(self):
        return self._phi


def normalize_basis(phi_np, dh, N):
    """Normalize each basis function so that (1/(2π)^2)∫φ_i dk = 1
    Then λ_i can be read directly as the variance contributed by the i-th spectral component."""
    # Discrete integral: (Δk)^2/(2π)^2 * Σ φ_i
    dk = 2 * np.pi / (N * dh)
    integ = phi_np.sum(axis=(1, 2)) * dk * dk / (2 * np.pi) ** 2
    integ = np.where(integ <= 0, 1.0, integ)
    return phi_np / integ[:, None, None], integ


# ---------------------------------------------------------------- Convenience wrappers
class SpectralCovariance:
    """Complete forward pass for a spectral-density-parameterized covariance: S(k) -> C(h) lookup table

    Parameter layout: theta = [log_w (M,), nu_raw (1,)]
    """

    def __init__(self, N=128, dh=None, window='hann', radii=None, sig_rs=None,
                 n_ang=12, sig_t=0.55, q=1.65, s_ratio=0.55, ring_kind='gauss',
                 hole_p=2.0, s_ratios=None):
        if dh is None or dh <= 0:
            raise ValueError("dh (grid cell size) is required and must be > 0; "
                             "krigax does not assume any dataset-specific spacing")
        self.N, self.dh, self.window = N, dh, window
        kx, ky, kmag, kth, win, info = make_kgrid(N, dh, window)
        self.kx, self.ky, self.kmag, self.kth = kx, ky, kmag, kth
        self.win, self.info = jnp.asarray(win), info

        widths = tuple(s_ratios) if s_ratios else (s_ratio,)
        if radii is None:
            specs = PolarGaussianBasis.default_lattice(
                info['kmax'], info['dk'], q=q, n_ang=n_ang, s_ratio=s_ratio,
                ring_kind=ring_kind, s_ratios=widths)
            self.basis = PolarGaussianBasis(specs, n_ang, sig_t, kmag, kth,
                                            hole_p=hole_p)
        else:
            raise NotImplementedError('for custom radii, construct with specs instead')
        phi = self.basis.phi
        phi, integ = normalize_basis(phi, dh, N)
        self.phi = jnp.asarray(phi, dtype=jnp.float32)   # (M,N,N), float32 saves memory
        self.M = phi.shape[0]
        self.phi_integral = integ

        # --- Indices needed for per-shell width interpolation -------------------------------------
        # If the dictionary places multiple widths at the same radius (s_ratios), each "shell" may interpolate
        # continuously between broad and narrow atoms: φ_eff = (1-t_s)φ_broad + t_s φ_narrow, t_s∈(0,1).
        # Since φ_broad, φ_narrow >= 0 and t∈(0,1), φ_eff >= 0, so S>=0 still holds —
        # positive definiteness is preserved, and Q changes from "a hyperparameter to tune by hand" into "a learnable continuous quantity".
        meta = self.basis.meta
        is_ring = np.array([m[0] != 'dc' for m in meta])
        rr = np.array([m[1] for m in meta])
        ss = np.array([m[3] for m in meta])
        self.is_broad = np.zeros(len(meta), dtype=bool)
        self.shell = np.full(len(meta), -1, dtype=np.int32)
        if len(widths) > 1:
            ur = np.unique(np.round(rr[is_ring], 12))
            for k, rv in enumerate(ur):
                idx = np.where(is_ring & (np.round(rr, 12) == rv))[0]
                self.shell[idx] = k
                self.is_broad[idx[np.argmax(ss[idx])]] = True
        self.n_shell = int(self.shell.max() + 1) if len(self.shell) else 0

    # --- Forward ---
    def eff_w(self, log_w, raw_t=None):
        """Nonnegative effective weights: base weights × per-shell broad/narrow interpolation factors (∈(0,1))"""
        w = jax.nn.softplus(log_w)
        if raw_t is None or self.n_shell == 0:
            return w
        t = jax.nn.sigmoid(raw_t)                                  # (S,)
        sh = jnp.asarray(np.maximum(self.shell, 0))
        f = jnp.where(jnp.asarray(self.is_broad), 1.0 - t[sh], t[sh])
        f = jnp.where(jnp.asarray(self.shell < 0), 1.0, f)
        return w * f

    def spectrum(self, log_w, tau2_raw=None, raw_t=None):
        """S(k) = win * Σ eff_w_i φ_i(k); eff_w >= 0 hence S >= 0"""
        S = jnp.tensordot(self.eff_w(log_w, raw_t), self.phi, axes=1)
        return S * self.win

    def covariance(self, log_w):
        S = self.spectrum(log_w)
        return spectrum_to_cov(S, self.dh)

    # --- Variogram ---
    def variogram(self, log_w, tau2, dxy):
        C = self.covariance(log_w)
        c0 = C[0, 0] + tau2
        ch = cov_lookup(C, dxy, self.dh)
        return c0 - ch, C

    # --- Initialization ---
    def init_params(self, var_target=1.0, tau2=0.05):
        """Make the total integral of the initial spectrum ≈ var_target (unit variance after normalization)"""
        M = self.M
        lam = (var_target - tau2) / M
        log_w = np.full(M, np.log(np.expm1(lam))) if lam > 1e-6 else np.full(M, -2.0)
        return dict(log_w=jnp.asarray(log_w), tau2=jnp.asarray(np.log(np.expm1(tau2))))
