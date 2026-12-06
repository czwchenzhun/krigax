# -*- coding: utf-8 -*-
"""Covariance / variogram model objects (unified interface).

The models themselves contain no dataset constants. ``dh`` (cell size) and ``range_bounds`` (range prior interval)
must be supplied by the caller, or derived from the cell size by :func:`bounds_from_cell`.
"""
from __future__ import annotations

import numpy as np

from ._core import (
    SpectralModel, MaternModel, ShapiroBothaModel, PointMassModel,
    MaternHoleModel, NuggetFloor, fit_nnls,
    _matern_rho, _aniso_distance, _bounded, softplus_inv,
)

__all__ = [
    "SpectralModel", "MaternModel", "ShapiroBothaModel", "PointMassModel",
    "MaternHoleModel", "NuggetFloor", "fit_nnls", "NU_LADDERS", "MAKE_MODEL",
    "make_model", "bounds_from_cell", "nu_ladder",
]

#: Fixed smoothness ladders for nested Matérn. For K structures, take the first K entries.
#: These were previously redefined in three experiment scripts; they are now consolidated here.
#: Note: there is no "fixed two-structure" preset; K is chosen/searched explicitly by the caller.
NU_LADDERS = {
    "mixed": {
        1: (1.5,),
        2: (0.5, 1.5),
        3: (0.5, 1.5, 2.5),
        4: (0.5, 1.5, 2.5, "gau"),
        5: (0.5, 0.5, 1.5, 2.5, "gau"),
    },
    "fixed": {
        1: (1.5,),
        2: (0.5, 1.5),
        3: (0.5, 1.5, 0.5),
        4: (0.5, 1.5, 0.5, 1.5),
        5: (0.5, 1.5, 0.5, 1.5, 0.5),
    },
}


def nu_ladder(K: int, kind: str = "mixed"):
    """Return the smoothness tuple for K structures; cycle through the table entries when K exceeds its range."""
    table = NU_LADDERS[kind]
    if K in table:
        return table[K]
    base = table[max(table)]
    return tuple(base[i % len(base)] for i in range(K))


def bounds_from_cell(cell: float, n_cells: int | None = None):
    """Derive range prior bounds from the cell size, avoiding hard-coded dataset-specific kilometer values in the package.

    Returns ``(range_bounds, ratio_bounds, var_bounds)``. When ``n_cells`` is given, the upper bound is half the
    field extent; otherwise it is ``200 * cell``.
    """
    hi = 0.5 * n_cells * cell if n_cells else 200.0 * cell
    return (2.0 * cell, max(hi, 4.0 * cell)), (0.05, 1.0), (1e-4, 10.0)


def make_model(name: str, *, cell: float = 1.0, K: int | None = None,
               nus=None, N: int = 128, scale: float = 1.0, **kw):
    """Model factory.

    Parameters
    ----------
    name : ``matern`` | ``nested_matern`` | ``spectral`` | ``shapiro_botha``
           | ``point_mass`` | ``matern_hole``
    cell : Coordinate spacing (required for spectral models; used by Matérn to derive range prior bounds).
    K : Number of nested structures; required for ``nested_matern`` (the package has no fixed two-structure preset).
    nus : Explicit smoothness ladder; by default given by :func:`nu_ladder`.
    scale : Magnitude of the values, used to scale the prior bounds of variance and nugget.
    """
    key = name.lower().replace('-', '_')
    if key in ('mat2', 'fixed_two_structure', 'fixed2'):
        raise ValueError(
            "'mat2' (a fixed two-structure baseline) is intentionally not "
            "part of krigax; use make_model('nested_matern', K=2, ...) or "
            "search K with method='pso' / 'cv_wls'")
    rb, ab, vb = bounds_from_cell(cell, kw.pop('n_cells', None))
    vb = (vb[0] * scale ** 2, vb[1] * scale ** 2)
    if key in ('matern', 'matern1', 'single_matern'):
        return MaternModel(n_comp=1, nus=(1.5,), range_bounds=rb,
                           ratio_bounds=ab, var_bounds=vb, **kw)
    if key in ('nested_matern', 'nested', 'mats'):
        if K is None:
            raise ValueError("nested_matern requires an explicit K; "
                             "krigax has no fixed two-structure preset")
        return MaternModel(n_comp=K, nus=nus or nu_ladder(K),
                           per_structure_aniso=True, range_bounds=rb,
                           ratio_bounds=ab, var_bounds=vb, **kw)
    if key in ('spectral', 'bochner', 'anis'):
        return SpectralModel(N=N, dh=cell, nug_bounds=(1e-5 * scale ** 2,
                                                       2.0 * scale ** 2), **kw)
    if key in ('shapiro_botha', 'isos'):
        # The lower frequency bound corresponds to one fundamental frequency of the spectral table, the upper bound to the spatial Nyquist frequency; units are determined by cell.
        t_lo = kw.pop('t_lo', 2.0 * np.pi / (N * cell))
        t_hi = kw.pop('t_hi', np.pi / cell)
        return ShapiroBothaModel(t_range=(t_lo, t_hi), var_bounds=vb, **kw)
    if key in ('point_mass', 'pm'):
        r_lo = kw.pop('r_lo', 2.0 * np.pi / (N * cell))
        r_hi = kw.pop('r_hi', np.pi / cell)
        return PointMassModel(r_range=(r_lo, r_hi), var_bounds=vb, **kw)
    if key in ('matern_hole', 'hole'):
        return MaternHoleModel(n_comp=K or 1, nus=nus or nu_ladder(K or 1),
                               range_bounds=rb, ratio_bounds=ab,
                               var_bounds=vb, **kw)
    raise KeyError("unknown model %r; available: matern, nested_matern, spectral, "
                   "shapiro_botha, point_mass, matern_hole" % name)


MAKE_MODEL = make_model
