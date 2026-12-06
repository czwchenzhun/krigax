# -*- coding: utf-8 -*-
"""Empirical variogram functions (regular-grid FFT convention + signed lag maps for point clouds).

1. ``variogram_map``: **half-map** variogram ``gamma(i,j)`` on a regular grid field, containing only the nonnegative
   lag quadrant, based on zero-padded FFT linear cross-correlation, with pair-count weights. Used for the training loss.
   ⚠ The half-map covers only azimuths ``[0, 90)``; **directional anisotropy analysis must use
   the full signed lag map from :func:`signed_variogram_map`**.
2. ``signed_variogram_map``: full two-dimensional lag map (all four quadrants), binned from a point cloud or grid field,
   directly alignable with the fully signed lag vectors of ``dxy``.
3. ``directional_variogram`` / ``bin_variogram``: variogram curves for plotting and diagnostics.
4. ``loss_weights``: weighted least-squares weights, supporting three conventions: ``n`` / ``logbin`` / ``rel``
   (``rel`` corresponds to the relative-error weights of Cressie 1985).
"""
from __future__ import annotations
import numpy as np


def _corr(a, b):
    """Linear (non-circular) cross-correlation: c[k] = Σ_x a[x] b[x+k], components with k >= 0

    Zero-padding to (2Ny, 2Nx) removes periodic wrap-around.
    """
    ny, nx = a.shape
    A = np.fft.rfft2(a, s=(2 * ny, 2 * nx))
    B = np.fft.rfft2(b, s=(2 * ny, 2 * nx))
    c = np.fft.irfft2(A * np.conj(B), s=(2 * ny, 2 * nx))
    return c[:ny, :nx]


def variogram_map(z):
    """Full empirical variogram map

    γ(i,j) = 0.5 * mean[ (z(x) - z(x+h))^2 ],  h = (i*Δ, j*Δ)

    Returns
    -------
    gamma : (Ny,Nx)  corresponds to lag indices (j,i) (row/column 0 is the zero lag)
    n     : (Ny,Nx)  number of valid pairs at each lag
    """
    one = np.ones_like(z, dtype=np.float64)
    z2 = z.astype(np.float64) ** 2
    n = _corr(one, one)
    s1 = _corr(z2, one)
    s2 = _corr(one, z2)
    s12 = _corr(z.astype(np.float64), z.astype(np.float64))
    with np.errstate(invalid='ignore', divide='ignore'):
        gamma = 0.5 * (s1 + s2 - 2 * s12) / n
    gamma[0, 0] = 0.0
    return gamma, n


def variogram_map_masked(z, m):
    """Empirical variogram map under sparse/irregular sampling (masked version)

    Uses the same zero-padded FFT linear cross-correlation as `variogram_map`, with z replaced by m·z:
        n(h)   = Σ_x m(x)m(x+h)
        γ(h)   = 0.5/n(h) · Σ_x m(x)m(x+h) [z(x) - z(x+h)]²
    Hence at lags with no pairs γ is naturally 0 and the weight is 0, requiring no special handling.

    Use: control "the sample size n used for variogram estimation" to produce sample-size learning curves.
    """
    m = np.asarray(m, dtype=np.float64)
    zz = np.where(m > 0, np.asarray(z, dtype=np.float64), 0.0)
    n = _corr(m, m)
    s1 = _corr(zz ** 2, m)
    s2 = _corr(m, zz ** 2)
    s12 = _corr(zz, zz)
    with np.errstate(invalid='ignore', divide='ignore'):
        gamma = 0.5 * (s1 + s2 - 2 * s12) / np.maximum(n, 1.0)
    gamma = np.where(n > 0, gamma, 0.0)
    gamma[0, 0] = 0.0
    return gamma, n


def lag_vectors(ny, nx, cell):
    """Lag vectors (ny,nx,2) and distances corresponding to variogram_map"""
    i = np.arange(nx) * cell
    j = np.arange(ny) * cell
    XX, YY = np.meshgrid(i, j, indexing='xy')
    dxy = np.stack([XX, YY], axis=-1)
    return dxy, np.hypot(XX, YY)


def directional_variogram(z, cell, directions=((1, 0), (0, 1), (1, 1), (1, -1)),
                          nmax=None):
    """Variogram curves along specified grid directions. directions are integer unit vectors of (column step, row step)."""
    ny, nx = z.shape
    zc = z - z.mean()
    if nmax is None:
        nmax = min(ny, nx)
    out = {}
    for (ux, uy) in directions:
        hs, gs, ns = [], [], []
        for s in range(1, nmax):
            sx, sy = int(round(ux * s)), int(round(uy * s))
            if sx == 0 and sy == 0:
                continue
            a = zc[max(0, sy):ny + min(0, sy), max(0, sx):nx + min(0, sx)]
            b = zc[max(0, -sy):ny + min(0, -sy), max(0, -sx):nx + min(0, -sx)]
            if a.size < 4:
                break
            hs.append(np.hypot(sx, sy) * cell)
            gs.append(0.5 * np.mean((a - b) ** 2))
            ns.append(a.size)
        out[(ux, uy)] = dict(h=np.array(hs), gamma=np.array(gs), n=np.array(ns))
    return out


def bin_variogram(dxy, gamma, n, cell, nh=24, hmax_frac=0.5, angle=None,
                  angle_tol=22.5):
    """Bin the full-lag variogram map by distance (with optional azimuth filtering) to obtain a classical variogram curve"""
    ny, nx = gamma.shape
    D = np.hypot(dxy[..., 0], dxy[..., 1])
    hmax = hmax_frac * min(ny, nx) * cell
    m = (D > 0) & (D <= hmax) & (n > 0)
    if angle is not None:
        th = np.degrees(np.arctan2(dxy[..., 1], dxy[..., 0])) % 180.0
        d = np.abs(((th - angle + 90) % 180) - 90)
        m &= (d <= angle_tol)
    edges = np.linspace(0, hmax, nh + 1)
    idx = np.digitize(D[m], edges) - 1
    dv = D[m]
    gv = gamma[m]
    nv = n[m]
    hb = np.full(nh, np.nan)
    gb = np.full(nh, np.nan)
    nb = np.zeros(nh)
    for b in range(nh):
        s = idx == b
        if s.sum() == 0:
            continue
        w = nv[s]
        hb[b] = np.average(dv[s], weights=w)
        gb[b] = np.average(gv[s], weights=w)
        nb[b] = w.sum()
    ok = ~np.isnan(gb)
    return dict(h=hb[ok], gamma=gb[ok], n=nb[ok])


def loss_weights(n, dxy, cell, hmax_frac=0.5, power=1.0, taper=True,
                 scheme='n', nh=24, gamma=None):
    """Variogram fit weights

    scheme='n'      : Pair count n(h) (× optional cosine taper). Short lags dominate,
                      suppressing the oscillation information at long lags (hence ring spectra are unidentifiable).
    scheme='logbin' : **Logarithmic binning by distance with equal total weight per bin**. The absolute advantage of
                      short lags is flattened, giving long lags a comparable say to short lags; this is the key control
                      for testing "spectral identifiability".
    scheme='rel'    : **Relative-error weights** n(h)/γ̂(h)² (weighted least squares of Cressie 1985). After dividing
                      by γ̂², long lags with large γ no longer dominate the loss, and fine structure near the origin
                      (γ~0.01, exactly what 24-neighborhood kriging relies on) gets a say comparable to long lags.
                      Requires `gamma` to be passed.
    """
    ny, nx = n.shape
    D = np.hypot(dxy[..., 0], dxy[..., 1])
    hmax = hmax_frac * min(ny, nx) * cell
    m = (D > 0) & (D <= hmax)
    if scheme == 'logbin':
        edges = np.geomspace(cell * 0.5, hmax, nh + 1)
        idx = np.clip(np.digitize(D, edges) - 1, 0, nh - 1)
        cnt = np.bincount(idx[m], minlength=nh).astype(np.float64)
        w = np.where(m, 1.0 / np.maximum(cnt[idx], 1.0), 0.0)
        return w
    if scheme == 'rel':
        if gamma is None:
            raise ValueError("scheme='rel' needs gamma")
        g = np.asarray(gamma, dtype=np.float64)
        # Floor: avoid weight explosion as γ̂→0 (h→0). Use 5% of the median γ̂ within hmax
        ref = np.median(g[m]) if m.any() else 1.0
        gf = np.maximum(g, 0.05 * max(ref, 1e-12))
        w = np.where(m, np.asarray(n, dtype=np.float64) / gf ** 2, 0.0)
    else:
        w = np.where(D > 0, n, 0.0).astype(np.float64)
        w = w * m
    w = w * m
    if taper:
        # 1/2 (1 + cos(pi * D/hmax)), smoothly goes to zero at hmax
        t = np.clip(D / hmax, 0, 1)
        w = w * 0.5 * (1 + np.cos(np.pi * t))
    w = w ** power
    return w


# ------------------------------------------------------------------ signed full-lag maps
def signed_lag_vectors(radius, cell):
    """Full signed lag grid ``(2R+1, 2R+1, 2)``, centered at (0,0)."""
    ax = np.arange(-radius, radius + 1) * cell
    xx, yy = np.meshgrid(ax, ax, indexing='xy')
    return np.stack([xx, yy], axis=-1), np.hypot(xx, yy)


def signed_variogram_map(z=None, cell=1.0, radius=None, mask=None,
                         coords=None, values=None, max_lag=None,
                         chunk=512):
    """Full two-dimensional (signed) empirical variogram map, for regular grid fields or arbitrary point clouds.

    The two input forms are mutually exclusive:
      * ``z`` is a two-dimensional regular grid field; ``mask`` is optional (sparse sampling).
      * ``coords`` are ``(n,2)`` point coordinates and ``values`` are ``(n,)`` values.

    Returns
    -------
    gamma : ``(2R+1, 2R+1)``, with center ``(R,R)`` corresponding to the zero lag.
    n     : Number of valid pairs, same shape.
    dxy   : Signed lag vectors of shape ``(2R+1, 2R+1, 2)``.
    """
    if z is not None:
        zg = np.asarray(z, dtype=np.float64)
        ny, nx = zg.shape
        if radius is None:
            radius = min(ny, nx) // 2
        mg = np.ones((ny, nx), dtype=bool) if mask is None else np.asarray(mask, bool)
        ii, jj = np.where(mg)
        coords = np.column_stack([jj * cell, ii * cell])
        values = zg[ii, jj]
    if coords is None or values is None:
        raise ValueError("provide either z= or (coords, values)")
    X = np.asarray(coords, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64).ravel()
    if radius is None:
        span = np.ptp(X, axis=0).max()
        radius = int(max(2, np.ceil(0.5 * span / cell)))
    R = int(radius)
    size = 2 * R + 1
    sum_g = np.zeros((size, size), dtype=np.float64)
    cnt = np.zeros((size, size), dtype=np.float64)

    # O(n^2) point pairs, with memory controlled by chunk; keep only lags with |dx|,|dy| <= R*cell.
    n = len(v)
    limit = R * cell
    for s in range(0, n, chunk):
        d = X[s:s + chunk, None, :] - X[None, :, :]
        semi = 0.5 * (v[s:s + chunk, None] - v[None, :]) ** 2
        ix = np.rint(d[..., 0] / cell).astype(np.int64) + R
        iy = np.rint(d[..., 1] / cell).astype(np.int64) + R
        ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size) \
             & (np.abs(d[..., 0]) <= limit + 1e-9) \
             & (np.abs(d[..., 1]) <= limit + 1e-9)
        flat = np.ravel_multi_index((iy[ok], ix[ok]), (size, size))
        cnt += np.bincount(flat, minlength=size * size).reshape(size, size)
        sum_g += np.bincount(flat, weights=semi[ok],
                             minlength=size * size).reshape(size, size)
    with np.errstate(invalid='ignore', divide='ignore'):
        gamma = np.where(cnt > 0, sum_g / np.maximum(cnt, 1.0), 0.0)
    gamma[R, R] = 0.0
    dxy, _ = signed_lag_vectors(R, cell)
    if max_lag is not None:
        D = np.hypot(dxy[..., 0], dxy[..., 1])
        gamma = np.where(D <= max_lag, gamma, 0.0)
        cnt = np.where(D <= max_lag, cnt, 0)
    return gamma, cnt, dxy


def weights_from_counts(counts, dxy, hmax_frac=0.5, power=1.0,
                        scheme='n', gamma=None, nh=24):
    """Generate fit weights from the pair counts of a signed lag map.

    The lag spacing is inferred from ``dxy`` so that the cutoff is
    ``hmax_frac * min(ny, nx) * cell``, matching :func:`loss_weights` and
    keeping the cosine taper effective over the same lag range.
    """
    counts = np.asarray(counts, dtype=np.float64)
    dxy = np.asarray(dxy, dtype=np.float64)
    ny, nx = counts.shape
    D = np.hypot(dxy[..., 0], dxy[..., 1])
    ux = np.unique(np.round(np.asarray(dxy[..., 0]).ravel(), 12))
    cell = float(np.min(np.diff(ux))) if ux.size > 1 else 1.0
    hmax = hmax_frac * min(ny, nx) * cell
    hmax = max(hmax, 1e-9)
    m = (D > 0) & (D <= hmax)
    if scheme == 'logbin':
        edges = np.geomspace(max(D[D > 0].min() * 0.5, 1e-9), hmax, nh + 1) \
            if np.any(D > 0) else np.linspace(0, hmax, nh + 1)
        idx = np.clip(np.digitize(D, edges) - 1, 0, nh - 1)
        c = np.bincount(idx[m], minlength=nh).astype(float)
        w = np.where(m, 1.0 / np.maximum(c[idx], 1.0), 0.0)
    elif scheme == 'rel':
        if gamma is None:
            raise ValueError("scheme='rel' needs gamma")
        g = np.asarray(gamma, float)
        ref = np.median(g[m]) if m.any() else 1.0
        gf = np.maximum(g, 0.05 * max(ref, 1e-12))
        w = np.where(m, counts / gf ** 2, 0.0)
    else:
        w = np.where(m, counts, 0.0)
    if scheme != 'logbin':
        t = np.clip(D / hmax, 0, 1)
        w = w * 0.5 * (1 + np.cos(np.pi * t))
    return w ** power
