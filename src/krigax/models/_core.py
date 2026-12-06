# -*- coding: utf-8 -*-
"""Unified covariance / variogram model interface (krigax core).

All models expose the same set of functions, so they can be swapped directly in kriging, LOOCV, and conditional simulation:

    init_params()                     -> dict (jax pytree)
    total_variance(params)            -> scalar (sill = sigma^2 + nugget)
    cov_smooth(params, dxy)           -> C(h) without the nugget
    gamma(params, dxy)                -> gamma(h), gamma(0)=0
    nugget(params)                    -> nugget variance
    cov_closure(params)               -> (cov_fn, total_variance)
    n_params                          -> int

Models
------
``SpectralModel``   Two-dimensional anisotropic covariance parameterized by a nonnegative Bochner spectral density;
``MaternModel``     Sum of K anisotropic Matérn structures, with per-structure principal axis / axis ratio;
``ShapiroBothaModel``  Linear NNLS solution of an isotropic nonnegative spectral representation;
``PointMassModel``  Two-dimensional anisotropic point-mass spectrum (linearly solvable with nonnegative weights);
``MaternHoleModel``  Matérn with a hole-effect atom;
``NuggetFloor``     Adds a nugget floor to any model.

The methods in this module are **two-dimensional** (the spectral representation and the J0 isotropy theorem hold for d=2);
coordinate units are supplied by the caller, and the package contains no dataset-specific length constants. The idea of a
spectral mixture kernel comes from Wilson & Adams (2013), and nonnegative spectral dictionaries from Shapiro & Botha (1991) and
Huang, Hsing & Cressie (2011); here we only make a two-dimensional anisotropic extension and joint calibration.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import j0        # J₀ required by Shapiro–Botha (not provided by JAX 0.12)

from ..variogram import spectral_basis as sp

LOG2PI = jnp.log(2 * jnp.pi)


# ------------------------------------------------------------------ Utilities
def _pairwise_dxy(X):
    """X (n,2) -> (n,n,2) lag vectors X_j - X_i"""
    return X[None, :, :] - X[:, None, :]


def softplus_inv(y):
    y = np.maximum(np.asarray(y, dtype=np.float64), 1e-8)
    return np.log(np.expm1(y))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _bounded(raw, lo, hi):
    """Smooth box constraint: raw in R -> (lo, hi), preventing range/ratio/variance blow-ups that make the kriging system singular"""
    return lo + (hi - lo) * jax.nn.sigmoid(raw)


def _matern_rho(h, a, nu):
    """Matérn correlation function for h>=0 (km), with a the correlation length scale.

    nu is consistent with the parameterization below: for nu=1.5, taking k=sqrt(3)/a is equivalent to ell=a
    in the standard form (k = sqrt(2*nu)/ell). Hence the limit nu -> inf is exp(-h^2/(2 a^2)),
    i.e. the nu='gau' branch in this function; it has rho(a)=exp(-0.5)=0.607,
    forming a monotonic sequence with rho(a)=0.368/0.483/0.522 for 0.5/1.5/2.5.
    """
    h = jnp.maximum(h, 1e-12)
    if nu == 0.5:
        k = 1.0 / a
        return jnp.exp(-k * h)
    if nu == 1.5:
        k = jnp.sqrt(3.0) / a
        kh = k * h
        return (1.0 + kh) * jnp.exp(-kh)
    if nu == 2.5:
        k = jnp.sqrt(5.0) / a
        kh = k * h
        return (1.0 + kh + kh * kh / 3.0) * jnp.exp(-kh)
    if nu == 'gau':
        return jnp.exp(-0.5 * (h / a) ** 2)
    raise ValueError("nu must be in {0.5,1.5,2.5,'gau'}, got %r" % (nu,))


def _aniso_distance(dxy, angle, ratio):
    """Rotation + axis ratio -> equivalent isotropic distance. ratio = minor/major axis (<=1 means elongation along angle)

    Note: +1e-9 is used to avoid a NaN gradient from sqrt(0) when the lag is 0.
    """
    ca, sa = jnp.cos(angle), jnp.sin(angle)
    u = dxy[..., 0] * ca + dxy[..., 1] * sa       # major-axis component
    v = -dxy[..., 0] * sa + dxy[..., 1] * ca      # minor-axis component
    return jnp.sqrt(u * u + (v / ratio) ** 2 + 1e-9)


def _j0_jax(x):
    """Differentiable zeroth-order Bessel function of the first kind J₀(x), implemented in pure JAX.

    The current JAX ``scipy.special`` does not provide ``j0``; its ``bessel_jn`` requires a scalar order
    and cannot be used on batches of real inputs. We therefore use a piecewise rational approximation based on
    Abramowitz & Stegun 9.4.1 (|x|<=3) and 9.4.3 (|x|>=3): everything uses ``jnp``, so it is jit-able and autodifferentiable.
    With default float32 the maximum deviation from ``scipy.special.j0`` is about 1.2e-6 (x<=200),
    and about 5e-8 with x64 enabled. The pieces are clamped at 3.0 to avoid NaN gradients from 3/0
    in the branch that is not selected.
    """
    ax = jnp.abs(jnp.asarray(x))
    small = ax <= 3.0
    xs = jnp.where(small, 3.0, ax)
    y = (ax / 3.0) ** 2
    js = 1.0 + y * (-2.2499997 + y * (1.2656208 + y * (
        -0.3163866 + y * (0.0444479 + y * (-0.0039444 + y * 0.00021)))))
    z = 3.0 / xs
    f0 = 0.79788456 + z * (-0.00000077 + z * (-0.00552740 + z * (
        -0.00009512 + z * (0.00137237 + z * (-0.00072805 + z * 0.00014476)))))
    th = xs - 0.78539816 + z * (-0.04166397 + z * (-0.00003954 + z * (
        0.00262573 + z * (-0.00054125 + z * (-0.00029333 + z * 0.00013558)))))
    return jnp.where(small, js, f0 / jnp.sqrt(xs) * jnp.cos(th))


# ------------------------------------------------------------------ Spectral mixture
class SpectralModel:
    def __init__(self, N=128, dh=None, window='hann', radii=None, sig_rs=None,
                 n_ang=12, sig_t=0.55, nug_bounds=(1e-5, 2.0),
                 w_max=5.0, q=1.65, s_ratio=0.55, ring_kind='gauss',
                 s_ratios=None):
        if dh is None or dh <= 0:
            raise ValueError("dh (grid cell size) is required and must be > 0")
        self.sc = sp.SpectralCovariance(N=N, dh=dh, window=window, radii=radii,
                                        sig_rs=sig_rs, n_ang=n_ang, sig_t=sig_t,
                                        q=q, s_ratio=s_ratio, ring_kind=ring_kind,
                                        s_ratios=s_ratios)
        self.name = 'Spectral(Bochner)'
        self.n_params = self.sc.M + 1 + self.sc.n_shell
        self.nb = nug_bounds
        self.w_max = w_max

    def _w(self, params):
        w = self.sc.eff_w(params['log_w'], params.get('raw_t'))
        return jnp.clip(w, 0.0, self.w_max)

    def _tau2(self, params):
        return _bounded(params['raw_tau2'], *self.nb)

    def init_params(self, var_target=1.0, nugget=0.05, seed=0):
        M = self.sc.M
        lam = max((var_target - nugget) / M, 1e-4)
        log_w = np.full(M, float(softplus_inv(lam)))
        out = dict(log_w=jnp.asarray(log_w),
                   raw_tau2=jnp.asarray(_logit((nugget - self.nb[0]) / (self.nb[1] - self.nb[0]))))
        if self.sc.n_shell > 0:
            # t≈0.047: start from "full-width atoms" and let the optimizer decide which shells need to be narrowed
            out['raw_t'] = jnp.full((self.sc.n_shell,), -3.0)
        return out

    def table(self, params):
        S = jnp.tensordot(self._w(params), self.sc.phi, axes=1) * self.sc.win
        return sp.spectrum_to_cov(S, self.sc.dh)

    def spectrum(self, params):
        """Return the spectral density S(k) itself (for visualization and diagnostics)"""
        return jnp.tensordot(self._w(params), self.sc.phi, axes=1) * self.sc.win

    def total_variance(self, params):
        return self.table(params)[0, 0] + self._tau2(params)

    def cov_smooth(self, params, dxy, C=None):
        if C is None:
            C = self.table(params)
        return sp.cov_lookup(C, dxy, self.sc.dh)

    def gamma(self, params, dxy, C=None):
        if C is None:
            C = self.table(params)
        c0 = C[0, 0] + self._tau2(params)
        return c0 - sp.cov_lookup(C, dxy, self.sc.dh)

    def nugget(self, params):
        return self._tau2(params)

    def cov_closure(self, params):
        """Return (cov_fn, total_variance): cov_fn caches the spectrum table to avoid repeated iffts"""
        C = self.table(params)
        tv = C[0, 0] + self._tau2(params)
        dh = self.sc.dh
        return (lambda dxy: sp.cov_lookup(C, dxy, dh)), tv

    def describe(self, params):
        w = np.asarray(self._w(params))
        return dict(n_basis=len(w), var_total=float(self.total_variance(params)),
                    nugget=float(self.nugget(params)),
                    w_top=[round(float(v), 4) for v in np.sort(w)[::-1][:5]])


# ------------------------------------------------------------------ Matérn
class MaternModel:
    """Sum of n_comp anisotropic Matérn structures.

    With per_structure_aniso=True each structure has its own principal-axis angle and axis ratio (zonal anisotropy),
    which is more expressive than the usual "global geometric anisotropy" and is used as the **upper-bound baseline** of this study.

    All parameters pass through smooth box constraints, keeping range/axis ratio/variance/nugget within physically feasible
    intervals and thus avoiding singular ordinary-kriging systems caused by a "range far larger than the neighborhood"
    or an "axis ratio approaching zero".
    """

    def __init__(self, n_comp=1, nus=(1.5,), per_structure_aniso=True,
                 range_bounds=(15.0, 3000.0), ratio_bounds=(0.05, 1.0),
                 var_bounds=(1e-4, 10.0), nug_bounds=(1e-5, 2.0)):
        self.K = n_comp
        self.nus = tuple(nus[:n_comp]) if len(nus) >= n_comp else tuple([nus[-1]] * n_comp)
        self.per = per_structure_aniso
        self.name = ('Matérn' if n_comp == 1 else 'NestedMatérn×%d' % n_comp)
        self.n_params = 4 * n_comp + 1
        self.rb, self.ab, self.vb, self.nb = (range_bounds, ratio_bounds,
                                              var_bounds, nug_bounds)

    # --- Transformations ---
    def _sig2(self, p):
        return _bounded(p['raw_sigma2'], *self.vb)

    def _a(self, p):
        return _bounded(p['raw_range'], *self.rb)

    def _ratio(self, p):
        return _bounded(p['raw_ratio'], *self.ab)

    def _tau2(self, p):
        return _bounded(p['raw_tau2'], *self.nb)

    def init_params(self, var_target=1.0, nugget=0.05, ranges=None, seed=0):
        rng = np.random.default_rng(seed)
        K = self.K
        if ranges is None:
            ranges = np.geomspace(60.0, 220.0, K)
        ranges = np.clip(np.asarray(ranges, dtype=np.float64), *self.rb)
        sig2 = np.full(K, max((var_target - nugget) / K, 1e-3))
        v0, v1 = self.vb
        return dict(
            raw_sigma2=jnp.asarray(_logit((sig2 - v0) / (v1 - v0))),
            raw_range=jnp.asarray(_logit((ranges - self.rb[0]) / (self.rb[1] - self.rb[0]))),
            angle=jnp.asarray(rng.uniform(0, np.pi, K)),
            raw_ratio=jnp.asarray(_logit((np.full(K, 0.6) - self.ab[0]) / (self.ab[1] - self.ab[0]))),
            raw_tau2=jnp.asarray(_logit((nugget - self.nb[0]) / (self.nb[1] - self.nb[0]))),
        )

    def total_variance(self, params):
        return jnp.sum(self._sig2(params)) + self._tau2(params)

    def cov_smooth(self, params, dxy):
        sig2 = self._sig2(params)
        a = self._a(params)
        ang = params['angle']
        rat = self._ratio(params)
        if not self.per:
            ang = jnp.repeat(ang[:1], self.K)
            rat = jnp.repeat(rat[:1], self.K)
        tot = 0.0
        for k in range(self.K):
            h = _aniso_distance(dxy, ang[k], rat[k])
            tot = tot + sig2[k] * _matern_rho(h, a[k], self.nus[k])
        return tot

    def gamma(self, params, dxy):
        c0 = jnp.sum(self._sig2(params)) + self._tau2(params)
        return c0 - self.cov_smooth(params, dxy)

    def nugget(self, params):
        return self._tau2(params)

    def cov_closure(self, params):
        return (lambda dxy: self.cov_smooth(params, dxy)), self.total_variance(params)

    def describe(self, params):
        return dict(
            n_comp=self.K,
            nus=list(self.nus),
            sigma2=[round(float(v), 4) for v in self._sig2(params)],
            range_km=[round(float(v), 1) for v in self._a(params)],
            angle_deg=[round(float(np.degrees(v)), 1) for v in params['angle']],
            ratio=[round(float(v), 3) for v in self._ratio(params)],
            nugget=round(float(self._tau2(params)), 4))


# ------------------------------------------------------------------ Shapiro–Botha
class ShapiroBothaModel:
    """Nonparametric isotropic variogram estimator of Shapiro & Botha (1991).

        gamma(h) = tau^2 + sum_j p_j (1 - Omega_d(t_j h)),   p_j >= 0

    In two dimensions ``Omega_2(x) = J_0(x)`` (the characteristic function of a ring measure in k-space),
    and conditional negative definiteness is guaranteed by the Bochner / Schoenberg theorem. The frequencies ``t_j``
    are fixed on a geometric grid and only the nonnegative weights ``p_j`` are learned, so the model is **linear**
    in the weights and the global optimum can be found by NNLS (see :func:`krigax.fitting.fit_nnls`),
    with no optimizer-convergence issues.

    Limitations: isotropy cannot represent elliptical structures, multiple principal axes, or structures whose main
    direction changes with scale; purely weighted least squares without a prediction term gives a biased sill estimate
    with inflated variance. The theorem takes the ``J_0`` form only for d=2, so this model is a two-dimensional method.

    Two parameterizations
    ---------------------
    * Linear parameters ``{'p', 'tau2'}``: produced by :meth:`params_from_nnls` for the NNLS
      global optimum; ``design`` / ``gamma`` / ``cov_smooth`` use scipy's exact ``J_0``,
      giving values that are bit-for-bit identical to the existing archive.
    * Differentiable parameters ``{'raw_p', 'raw_tau2'}``: produced by :meth:`init_params` and kept nonnegative by
      ``softplus``; ``gamma`` / ``cov_smooth`` use :func:`_j0_jax`,
      supporting end-to-end automatic differentiation of the joint "variogram term + LOOCV prediction term" loss.

    The two are the **same spectral representation**, differing only in calibration objective and optimizer. The
    differentiable path uses a rational approximation to ``J_0`` that differs from the exact ``J_0`` of the linear
    path by about 1e-6 (5e-8 with x64 enabled), far below the numerical precision of the NNLS solution itself.
    """

    def __init__(self, n_freq=30, t_range=(1e-3, 0.30), var_bounds=(1e-4, 10.0),
                 nug_bounds=(1e-5, 2.0)):
        self.n_freq = n_freq
        self.t = np.geomspace(t_range[0], t_range[1], n_freq)
        self.name = 'Shapiro–Botha'
        self.n_params = n_freq + 1
        self.vb, self.nb = var_bounds, nug_bounds

    @staticmethod
    def _differentiable(params):
        """Dispatch switch between the differentiable parameterization (``raw_p``) and the NNLS linear parameterization (``p``)."""
        return 'raw_p' in params

    def _p(self, params):
        if self._differentiable(params):
            return jax.nn.softplus(params['raw_p'])
        return np.asarray(params['p'], dtype=np.float64)

    def _tau2(self, params):
        if self._differentiable(params):
            return jax.nn.softplus(params['raw_tau2'])
        return float(np.asarray(params['tau2']))

    def init_params(self, var_target=1.0, nugget=0.05, **kw):
        """Initial values for the differentiable parameterization (for the joint-loss / Adam path).

        The NNLS path does not use initial values; its solution is given by :meth:`params_from_nnls`, so
        existing archived results are unaffected by this parameterization.
        """
        p0 = np.full(self.n_freq,
                     max(var_target - nugget, 1e-3) / self.n_freq)
        return dict(raw_p=jnp.asarray(softplus_inv(p0)),
                    raw_tau2=jnp.asarray(softplus_inv(nugget)))

    def design(self, dxy):
        """Return the (J+1, ...) design matrix: the first J rows are (1 − J₀(t_j|h|)) and the last row is 1 (nugget)"""
        h = np.linalg.norm(np.asarray(dxy, dtype=np.float64), axis=-1)
        shp = h.shape
        hv = h.ravel()
        B = 1.0 - j0(np.outer(self.t, hv))                  # (J, n)
        B = np.concatenate([B, np.ones((1, hv.size))], axis=0)
        return B.reshape((self.n_freq + 1,) + shp), hv

    def _h_flat(self, dxy):
        """Flattened view of lag magnitudes and the original spatial shape (for the differentiable path)."""
        d = jnp.asarray(dxy)
        shp = d.shape[:-1]
        h = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-12).ravel()
        return h, shp

    def gamma(self, params, dxy):
        if self._differentiable(params):
            h, shp = self._h_flat(dxy)
            B = 1.0 - _j0_jax(jnp.asarray(self.t)[:, None] * h[None, :])
            return (jnp.tensordot(self._p(params), B, axes=1).reshape(shp)
                    + self._tau2(params))
        B, _ = self.design(dxy)
        coef = np.concatenate([self._p(params), [self._tau2(params)]])
        return np.tensordot(coef, B, axes=1)

    def cov_smooth(self, params, dxy):
        """C(h) = Σ_j p_j J₀(t_j|h|)"""
        if self._differentiable(params):
            h, shp = self._h_flat(dxy)
            Cc = _j0_jax(jnp.asarray(self.t)[:, None] * h[None, :])
            return jnp.tensordot(self._p(params), Cc, axes=1).reshape(shp)
        h = np.linalg.norm(np.asarray(dxy, dtype=np.float64), axis=-1)
        p = self._p(params)
        return np.tensordot(p, j0(np.outer(self.t, h.ravel())), axes=1).reshape(h.shape)

    def total_variance(self, params):
        # Cannot use float(): the differentiable path raises ConcretizationTypeError under jit / tracing
        return jnp.sum(jnp.asarray(self._p(params))) + self._tau2(params)

    def nugget(self, params):
        return self._tau2(params)

    def cov_closure(self, params):
        return (lambda dxy: self.cov_smooth(params, dxy)), self.total_variance(params)

    def params_from_nnls(self, coef):
        return dict(p=coef[:-1], tau2=np.asarray(coef[-1]))

    def describe(self, params):
        p = np.asarray(self._p(params))
        tau2 = float(np.asarray(self._tau2(params)))
        top = np.argsort(p)[::-1][:5]
        return dict(n_freq=self.n_freq, sill=float(p.sum()),
                    nugget=tau2,
                    top=[(round(float(self.t[i]), 4), round(float(2 * np.pi / self.t[i]), 1),
                          round(float(p[i]), 4)) for i in top])


class _PointMassCov:
    """Covariance closure with a `block` fast path (used by kriging to avoid O(n·k²·J) memory)"""

    def __init__(self, model, params):
        self.m, self.p = model, params

    def __call__(self, dxy):
        return self.m.cov_smooth(self.p, dxy)

    def block(self, dxy_n):
        return self.m.cov_block(self.p, dxy_n)


class PointMassModel:
    """Point-mass (Dirac) spectral model: a two-dimensional anisotropic extension of Shapiro–Botha.

        S(k) = sum_i w_i delta(k - k_i),      w_i >= 0
        C(h) = sum_i w_i cos(k_i . h)
        gamma(h) = tau^2 + sum_i w_i [1 - cos(k_i . h)]

    Frequency atoms are arranged on a polar grid: ``n_rad`` geometrically spaced radii x ``n_ang`` directions
    (directions only need ``[0, pi)`` because ``cos(-k.h) = cos(k.h)``).

    With ``ring=True`` each radius keeps a single total weight that is split evenly across directions,
    ``(1/n_ang) sum_l cos(...) -> J_0(r|h|)``, reducing to Shapiro–Botha;
    ``ring=False`` relaxes the "equal weights in all directions" constraint and can express two-dimensional anisotropy.
    The atoms are strictly zero at the origin, and gamma is linear in the weights, so NNLS can find the global optimum.

    Note: a finite sum of cosines makes C(h) an almost-periodic function (it does not decay to 0), so under this model
    the "sill" means ``sum(w_i) + tau^2`` rather than the limit as ``h -> inf``.
    """

    def __init__(self, n_rad=24, n_ang=12, r_range=(3e-3, 0.30),
                 var_bounds=(1e-4, 10.0), nug_bounds=(1e-5, 2.0), ring=False):
        self.n_rad, self.n_ang = n_rad, n_ang
        self.ring = ring
        self.r = np.geomspace(r_range[0], r_range[1], n_rad)
        self.theta = np.linspace(0.0, np.pi, n_ang, endpoint=False)
        # Atom directions (n_rad*n_ang, 2)
        self.kvec = np.stack([np.outer(self.r, np.cos(self.theta)).ravel(),
                              np.outer(self.r, np.sin(self.theta)).ravel()], axis=1)
        self.name = 'PointMassRing' if ring else 'PointMass'
        self.n_params = (n_rad if ring else n_rad * n_ang) + 1
        self.vb, self.nb = var_bounds, nug_bounds

    # ---------------- Parameters ----------------
    def _w(self, params):
        """Return **per-atom** weights (n_rad*n_ang,). softplus enforces nonnegativity.

        With ring=True there is only one total weight w_r per radius, split evenly over n_ang directions:
            C(h) = Σ_r (w_r/n_ang) Σ_a cos(k_ra·h) → Σ_r w_r J₀(r|h|)
        This is exactly Shapiro–Botha (numerically verified to 4.4e-16), used as a control with the **same atom family,
        differing only in the anisotropy constraint**.
        """
        w = jax.nn.softplus(params['raw_w'])
        if self.ring:
            return jnp.repeat(w, self.n_ang) / self.n_ang
        return w

    def _tau2(self, params):
        return jax.nn.softplus(params['raw_tau2'])

    def init_params(self, var_target=1.0, nugget=0.05, seed=0, **kw):
        n = self.n_rad if self.ring else self.n_rad * self.n_ang
        w0 = max(var_target - nugget, 1e-3) / n
        return dict(raw_w=jnp.asarray(softplus_inv(np.full(n, w0))),
                    raw_tau2=jnp.asarray(softplus_inv(nugget)))

    def params_from_nnls(self, coef):
        """Convert the nonnegative coefficients found by NNLS back into this model's parameter dictionary"""
        return dict(raw_w=jnp.asarray(softplus_inv(coef[:-1])),
                    raw_tau2=jnp.asarray(softplus_inv(coef[-1])))

    # ---------------- Basis ----------------
    def _basis(self, dxy):
        """(J, ...) = 1 − cos(k_i · h), J = n_rad*n_ang

        Deliberately written as reshape + matmul rather than einsum('jd,...d->j...'): the latter
        degenerates on XLA into a huge transpose/broadcast, measured at 1.84 s/step (0.05 s for the matmul version).
        """
        dxy = jnp.asarray(dxy)
        shp = dxy.shape[:-1]
        J = self.kvec.shape[0]
        ph = jnp.reshape(dxy, (-1, 2)) @ jnp.asarray(self.kvec).T   # (nl, J)
        return jnp.transpose(1.0 - jnp.cos(ph)).reshape((J,) + tuple(shp))

    def design(self, dxy):
        """NumPy version of the design matrix (J+1, ...): the last row is 1 (nugget), for NNLS.

        With ring=True each radius gets only **one column** (directional average), so the number of columns is n_rad
        and the solved coefficient is the total weight at that radius.
        """
        d = np.asarray(dxy, dtype=np.float64)
        shp = d.shape[:-1]
        ph = d.reshape(-1, 2) @ self.kvec.T                          # (nl, J)
        Bc = 1.0 - np.cos(ph)
        J = self.kvec.shape[0]
        if self.ring:
            Bc = Bc.reshape(-1, self.n_rad, self.n_ang).mean(axis=2)  # (nl,n_rad)
            J = self.n_rad
        B = np.transpose(Bc).reshape((J,) + tuple(shp))
        B = np.concatenate([B, np.ones((1,) + tuple(shp))], axis=0)
        return B

    # ---------------- Variogram / covariance ----------------
    def gamma(self, params, dxy):
        B = self._basis(dxy)
        return jnp.tensordot(self._w(params), B, axes=1) + self._tau2(params)

    def cov_smooth(self, params, dxy):
        B = self._basis(dxy)
        return jnp.tensordot(self._w(params), 1.0 - B, axes=1)

    def total_variance(self, params):
        # Note: cannot use float(), otherwise ConcretizationTypeError is raised under jit/tracing
        return jnp.sum(self._w(params)) + self._tau2(params)

    def nugget(self, params):
        return self._tau2(params)

    def cov_block(self, params, dxy_n):
        """Kriging neighborhood block K[p,i,j] = C(x_i − x_j), **without** materializing an (n,k,k,J) intermediate

        Using the identity cos(k·(x_i−x_j)) = cos(k·x_i)cos(k·x_j) + sin(k·x_i)sin(k·x_j),
        memory drops from O(n·k²·J) to O(n·k·J). For n=400, k=24, J=360:
        83M → 3.5M (24×), with measured step time 1.36 s → about 0.05 s.
        """
        w = self._w(params)
        ph = jnp.reshape(dxy_n, (-1, 2)) @ jnp.asarray(self.kvec).T    # (n*k, J)
        ph = ph.reshape(dxy_n.shape[:-1] + (self.kvec.shape[0],))      # (n,k,J)
        c = jnp.cos(ph) * jnp.sqrt(w)
        s = jnp.sin(ph) * jnp.sqrt(w)
        K = jnp.matmul(c, jnp.swapaxes(c, -1, -2)) \
            + jnp.matmul(s, jnp.swapaxes(s, -1, -2))
        return K

    def cov_closure(self, params):
        m, p = self, params
        return _PointMassCov(m, p), m.total_variance(p)

    # ---------------- Diagnostics ----------------
    def atom_table(self, params, top=8):
        w = np.asarray(self._w(params)).reshape(self.n_rad, self.n_ang)
        if self.ring:
            wr = w.sum(axis=1)                      # total weight per radius
            idx = np.argsort(wr)[::-1][:top]
            return [dict(k=round(float(self.r[i]), 5),
                         wavelength_km=round(float(2 * np.pi / self.r[i]), 1),
                         angle_deg=None, weight=round(float(wr[i]), 4))
                    for i in idx]
        idx = np.argsort(w.ravel())[::-1][:top]
        out = []
        for i in idx:
            ir, ia = divmod(int(i), self.n_ang)
            out.append(dict(k=round(float(self.r[ir]), 5),
                            wavelength_km=round(float(2 * np.pi / self.r[ir]), 1),
                            angle_deg=round(float(np.degrees(self.theta[ia])), 1),
                            weight=round(float(w.ravel()[i]), 4)))
        return out

    def anisotropy(self, params):
        """Directional energy concentration at each radius (0=isotropic, 1=all energy in a single direction)"""
        w = np.asarray(self._w(params)).reshape(self.n_rad, self.n_ang)
        tot = w.sum()
        if tot <= 0:
            return 0.0
        # normalized entropy -> concentration
        p = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        ent = -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(self.n_ang)
        wt = w.sum(axis=1) / tot
        return float(np.sum(wt * (1.0 - ent)))

    def describe(self, params):
        return dict(n_atoms=self.n_rad * self.n_ang,
                    sill=float(jnp.sum(self._w(params))),
                    nugget=float(self.nugget(params)),
                    aniso_index=round(self.anisotropy(params), 3),
                    top=self.atom_table(params))


def fit_nnls(model, prob, stride=1, seed=0, max_rows=None):
    """Exact fit by nonnegative least squares (only for models linear in the weights, e.g. Shapiro–Botha)

    The solution is the global optimum, so there is no "optimizer failed to converge" issue. However, when there are
    many atoms (point-mass model: 30 radii × 12 directions = 360 columns), the Lawson–Hanson iteration is slow,
    so `stride` is provided to subsample the lag set regularly: the fit uses the subset but **evaluation still uses all lags**.
    As long as the remaining number of rows is still several times the number of columns, subsampling barely changes the solution.
    """
    from scipy.optimize import nnls
    _d = model.design(np.asarray(prob.dxy))
    B = _d[0] if isinstance(_d, tuple) else _d                # (J+1, ny, nx)
    A = B.reshape(B.shape[0], -1).T                           # (nlag, J+1)
    w = np.asarray(prob.weights).ravel()
    gt = np.asarray(prob.gamma_emp).ravel()
    m = w > 0
    if stride > 1:
        ny, nx = B.shape[1], B.shape[2]
        sub = np.zeros((ny, nx), dtype=bool)
        sub[::stride, ::stride] = True
        m = m & sub.ravel()
    idx = np.where(m)[0]
    if max_rows is not None and idx.size > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_rows, replace=False)
    sw = np.sqrt(w[idx])
    coef, _ = nnls(A[idx] * sw[:, None], gt[idx] * sw)
    return model.params_from_nnls(coef)


# ------------------------------------------------------------------ Hole-effect baseline
class MaternHoleModel(MaternModel):
    """Matérn (optionally nested) + hole-effect atom: ``C += s2_h * rho_nu(h_eq) * cos(w.h)``.

    Positive definiteness: ``FT[rho(h) cos(w.u.h)] = 0.5 [S(k-w) + S(k+w)]``; a shifted nonnegative spectrum
    remains nonnegative, so the sum of this atom and the original covariance is automatically positive definite. This is the classic
    hole-effect (periodic) model in geostatistics, corresponding to splitting the spectrum in two in k-space and translating the halves outward.

    The hole-effect atom is single-direction by default; with ``n_dir>1`` an equal-weight sum over directions is used,
    approximating the radial ``J_0(w|h|)``. The number of structures is specified explicitly by the caller; there is no fixed two-structure preset.
    """

    def __init__(self, n_comp=1, nus=(1.5,), per_structure_aniso=True,
                 omega_bounds=(1e-3, 0.30), hole_var_bounds=(1e-4, 4.0),
                 n_dir=1, **kw):
        super().__init__(n_comp=n_comp, nus=nus,
                         per_structure_aniso=per_structure_aniso, **kw)
        self.n_dir = n_dir
        self.name = 'NestedMatérn×%d+Hole%s' % (
            n_comp, '' if n_dir == 1 else '×%d' % n_dir)
        self.ob = omega_bounds
        self.hvb = hole_var_bounds
        self.n_params = 4 * n_comp + 3 + (1 if n_dir == 1 else 0)

    def _sig2_h(self, p):
        return _bounded(p['raw_sigma2_h'], *self.hvb)

    def _omega(self, p):
        return _bounded(p['raw_omega'], *self.ob)

    def init_params(self, var_target=1.0, nugget=0.05, ranges=None, seed=0):
        d = super().init_params(var_target=var_target, nugget=nugget,
                                ranges=ranges, seed=seed)
        v0, v1 = self.hvb
        d['raw_sigma2_h'] = jnp.asarray(_logit((0.3 - v0) / (v1 - v0)))
        d['raw_omega'] = jnp.asarray(_logit((0.03 - self.ob[0]) / (self.ob[1] - self.ob[0])))
        d['angle_h'] = jnp.asarray(0.0)
        return d

    def total_variance(self, params):
        return super().total_variance(params) + self._sig2_h(params)

    def cov_smooth(self, params, dxy):
        base = super().cov_smooth(params, dxy)
        h = _aniso_distance(dxy, params['angle_h'], self._ratio(params)[0])
        env = _matern_rho(h, self._a(params)[0], 1.5)
        om = self._omega(params)
        if self.n_dir == 1:
            proj = dxy[..., 0] * jnp.cos(params['angle_h']) \
                + dxy[..., 1] * jnp.sin(params['angle_h'])
            hole = jnp.cos(om * proj)
        else:
            # Equal-weight sum over directions = numerical substitute for radial J0(ω|h|) (directional discretization of a ring spectrum)
            hole = 0.0
            for j in range(self.n_dir):
                th = jnp.pi * j / self.n_dir
                proj = dxy[..., 0] * jnp.cos(th) + dxy[..., 1] * jnp.sin(th)
                hole = hole + jnp.cos(om * proj) / self.n_dir
        return base + self._sig2_h(params) * env * hole

    def describe(self, params):
        d = super().describe(params)
        d['hole_sigma2'] = round(float(self._sig2_h(params)), 4)
        d['hole_period_km'] = round(float(2 * jnp.pi / self._omega(params)), 1)
        d['hole_angle_deg'] = round(float(np.degrees(params['angle_h'])), 1)
        return d


class NuggetFloor:
    """Add a nugget floor to any model: ``tau2_eff = tau2 + floor`` (applied to both fitting and prediction).

    On regular grid data the nugget is not identifiable from sub-grid continuous structure, and high-capacity models
    drive the nugget to 0, causing the kriging matrix to lose diagonal dominance and the reconstruction error to grow
    as the number of conditioning points increases. ``floor = delta * Var(z)`` (typical ``delta`` about 0.02–0.05) is a
    numerical-stability **fuse, not a tuning parameter**: if the model's own nugget already exceeds the floor, the floor has no effect.

    ``gamma(h)`` is shifted by the same floor to keep the variogram loss consistent with the kriging covariance;
    at ``h=0`` the weight is always 0, so the loss value is unaffected.
    """

    def __init__(self, m, floor):
        self.m = m
        self.floor = float(floor)
        self.name = getattr(m, 'name', type(m).__name__)
        self.n_params = getattr(m, 'n_params', 0)

    def __getattr__(self, name):
        # Forward all other attributes of the underlying model (e.g. SpectralModel.sc)
        return getattr(object.__getattribute__(self, 'm'), name)

    def init_params(self, *a, **kw):
        return self.m.init_params(*a, **kw)

    def gamma(self, params, dxy, **kw):
        return self.m.gamma(params, dxy, **kw) + self.floor

    def cov_closure(self, params):
        cf, tv = self.m.cov_closure(params)
        return cf, tv + self.floor

    def total_variance(self, params):
        return self.m.total_variance(params) + self.floor

    def nugget(self, params):
        return self.m.nugget(params) + self.floor

    def spectrum(self, params):
        return self.m.spectrum(params)

    def describe(self, params):
        d = self.m.describe(params)
        d['nugget_floor'] = round(self.floor, 5)
        return d
