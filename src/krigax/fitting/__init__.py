# -*- coding: utf-8 -*-
"""Variogram / covariance fitting: all methods used in the paper (no fixed two-structure ``mat2`` preset)."""
from .problem import VariogramProblem, precompute_nbr_idx
from .protocol import Problem
from .losses import (loss_variogram, loss_loocv, make_loss, adam, lbfgs,
                     fit_until_converged, flatten_tree)
from .wls import (wls_least_squares, wls_objective, perturbed_init,
                  calibrate)
from .nnls import fit_nnls
from .cv import cv_wls
from .pso import (MaternBounds, decode, physical_to_params, params_to_unit,
                  extend_unit, make_sse_fn, pso_minimize, sse_of,
                  fit_nested_pso)
from .selection import RULES, select, compare_candidates
from .evaluation import evaluate_model, predict_grid
from .calibrate import FitResult, fit_variogram, METHODS

__all__ = [n for n in dir() if not n.startswith('_')]
