# -*- coding: utf-8 -*-
"""krigax — a JAX-accelerated geostatistics Python package.

    variogram fitting -> kriging -> conditional simulation

No TensorFlow / Keras / PyTorch dependencies; the interpolation kernels use JAX.

Quick start
--------
>>> import krigax as kx
>>> est = kx.Krigax(model="nested_matern", method="pso", cell=1.0)
>>> est.fit(z=field)
>>> mean, var = est.predict(query_points)

Scattered-point interpolation (JAX backend)
--------------------------------------
>>> ok = kx.OK(samples)                       # (n, d+1)
>>> values, variance = ok.execute(points, N=8, variogram=variogram)

For finer-grained control, see the submodules: ``variogram`` / ``models`` / ``fitting`` /
``kriging`` / ``simulation`` / ``metrics`` / ``io`` / ``datasets``.
"""
from __future__ import annotations

from . import config
from .config import enable_x64, x64_enabled
from . import utils, grid, metrics, splits
from . import variogram, models, kriging, fitting, simulation, io, datasets

__version__ = "0.1.0"

# ---- High-level entry point -------------------------------------------------------------
from .api import Krigax
from .fitting import (VariogramProblem, Problem, FitResult, fit_variogram, METHODS,
                      RULES, select, compare_candidates, evaluate_model,
                      wls_least_squares, fit_nnls, fit_nested_pso, cv_wls,
                      MaternBounds, make_loss, fit_until_converged)

# ---- Variogram functions -------------------------------------------------------------
from .variogram import (
    linear, power, gaussian, exponent, spherical, matern,
    get_model, VARIORAM_MODELS, IsotropicVariogram, NestedVariogram,
    VariogramBuilder, calculate_omnidirectional_variogram,
    calculate_default_variogram, empirical_curve,
    variogram_map, variogram_map_masked, signed_variogram_map,
    lag_vectors, directional_variogram, bin_variogram, loss_weights,
)

# ---- Models -----------------------------------------------------------------
from .models import (make_model, nu_ladder, NU_LADDERS, bounds_from_cell,
                     MaternModel, SpectralModel, ShapiroBothaModel,
                     PointMassModel, MaternHoleModel, NuggetFloor)

# ---- Interpolation / kriging / simulation --------------------------------------------------
from .kriging import (IDW, OK, SK, JAXIDW, JAXOK, JAXSK, interpolate,
                      krige, loocv, loocv_pred, ok_solve,
                      idw_batch, sk_batch, ok_batch, run_batched)
from .simulation import sgs
from .grid import Grid2D, Grid3D, rectilinear
from .splits import grid_split, random_split, make_split
from .metrics import (rmse, ss, variogram_reproduction, coverage,
                      crps_ensemble, spread, wasserstein1)
from .io import read_gslib_points, save_gslib_points, save_gslib_grid
from .datasets import gaussian_field

__all__ = [
    "__version__", "config", "enable_x64", "x64_enabled",
    "utils", "grid", "metrics", "splits", "variogram", "models", "kriging",
    "fitting", "simulation", "io", "datasets",
    "Krigax", "VariogramProblem", "Problem", "FitResult", "fit_variogram", "METHODS",
    "RULES", "select", "compare_candidates", "evaluate_model",
    "wls_least_squares", "fit_nnls", "fit_nested_pso", "cv_wls",
    "MaternBounds", "make_loss", "fit_until_converged",
    "linear", "power", "gaussian", "exponent", "spherical", "matern",
    "get_model", "VARIORAM_MODELS", "IsotropicVariogram", "NestedVariogram",
    "VariogramBuilder", "calculate_omnidirectional_variogram",
    "calculate_default_variogram", "empirical_curve",
    "variogram_map", "variogram_map_masked", "signed_variogram_map",
    "lag_vectors", "directional_variogram", "bin_variogram", "loss_weights",
    "make_model", "nu_ladder", "NU_LADDERS", "bounds_from_cell",
    "MaternModel", "SpectralModel", "ShapiroBothaModel", "PointMassModel",
    "MaternHoleModel", "NuggetFloor",
    "IDW", "OK", "SK", "JAXIDW", "JAXOK", "JAXSK", "interpolate",
    "krige", "loocv", "loocv_pred", "ok_solve",
    "idw_batch", "sk_batch", "ok_batch", "run_batched", "sgs",
    "Grid2D", "Grid3D", "rectilinear", "grid_split", "random_split",
    "make_split", "rmse", "ss", "variogram_reproduction", "coverage",
    "crps_ensemble", "spread", "wasserstein1",
    "read_gslib_points", "save_gslib_points", "save_gslib_grid",
    "gaussian_field",
]
