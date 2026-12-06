# -*- coding: utf-8 -*-
"""Variogram functions: classical models, empirical estimation, fitters, and the Bochner spectral dictionary."""
from .classical import (
    linear, power, gaussian, exponent, spherical, matern,
    VARIORAM_MODELS, VARIORAM_MODEL_MAP, VariogramModelMap, get_model,
    n_params_of, initial_guess, parameter_bounds,
    IsotropicVariogram, NestedVariogram,
)
from .builder import (
    VariogramBuilder, NestVariogram, residual, search_lags, search2d, search3d,
    calculate_omnidirectional_variogram, calculate_default_variogram,
    calculate_default_variogram_2d, calculate_default_variogram_3d,
    empirical_curve,
)
from .empirical import (
    variogram_map, variogram_map_masked, lag_vectors, directional_variogram,
    bin_variogram, loss_weights, signed_lag_vectors, signed_variogram_map,
    weights_from_counts,
)
from . import spectral_basis

__all__ = [n for n in dir() if not n.startswith('_')]
