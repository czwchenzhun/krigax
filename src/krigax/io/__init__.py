# -*- coding: utf-8 -*-
"""File I/O (GSLIB). This module introduces no packages beyond the core dependencies."""
from .gslib import (read_gslib_points, save_gslib_points, save_gslib_grid,
                    readGslibPoints, saveGslibPoints, saveGslibGrid)

__all__ = ["read_gslib_points", "save_gslib_points", "save_gslib_grid",
           "readGslibPoints", "saveGslibPoints", "saveGslibGrid"]
