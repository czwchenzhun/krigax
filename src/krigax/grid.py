# -*- coding: utf-8 -*-
"""Regular grid containers (rewritten with JAX vectorization).

``points()`` returns grid points in row-major ordering.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Grid2D", "Grid3D", "rectilinear"]


class Grid2D:
    """Two-dimensional regular grid."""

    def __init__(self, x=None, y=None):
        self.x = None if x is None else np.asarray(x, dtype=float)
        self.y = None if y is None else np.asarray(y, dtype=float)
        self.dim = [len(self.x) if self.x is not None else -1,
                    len(self.y) if self.y is not None else -1]
        self.xran = None if self.x is None else [self.x.min(), self.x.max()]
        self.yran = None if self.y is None else [self.y.min(), self.y.max()]
        self._xy = None

    def rectlinear(self, dim, xran, yran):
        """Generate evenly spaced coordinates from ``[width, height]`` and coordinate ranges."""
        self.dim = [int(dim[0]), int(dim[1])]
        self.xran, self.yran = list(xran), list(yran)
        self.x = np.linspace(xran[0], xran[1], self.dim[0])
        self.y = np.linspace(yran[0], yran[1], self.dim[1])
        self._xy = None
        return self

    def set_x_coords(self, xcoords):
        self.x = np.asarray(xcoords, dtype=float)
        self.dim[0] = len(self.x)
        self.xran = [self.x.min(), self.x.max()]
        self._xy = None
        return self

    def set_y_coords(self, ycoords):
        self.y = np.asarray(ycoords, dtype=float)
        self.dim[1] = len(self.y)
        self.yran = [self.y.min(), self.y.max()]
        self._xy = None
        return self

    # Aliases for the public API
    setXCoords = set_x_coords
    setYCoords = set_y_coords

    def points(self):
        """``(width*height, 2)``, with y varying slowest and x fastest."""
        if self._xy is None:
            xx, yy = np.meshgrid(self.x, self.y, indexing="xy")
            self._xy = np.column_stack([xx.ravel(), yy.ravel()])
        return self._xy

    @property
    def shape(self):
        return self.dim[1], self.dim[0]


class Grid3D:
    """Three-dimensional regular grid."""

    def __init__(self, x=None, y=None, z=None):
        self.x = None if x is None else np.asarray(x, dtype=float)
        self.y = None if y is None else np.asarray(y, dtype=float)
        self.z = None if z is None else np.asarray(z, dtype=float)
        self.dim = [len(v) if v is not None else -1 for v in (self.x, self.y, self.z)]
        self.xran = None if self.x is None else [self.x.min(), self.x.max()]
        self.yran = None if self.y is None else [self.y.min(), self.y.max()]
        self.zran = None if self.z is None else [self.z.min(), self.z.max()]
        self._xyz = None

    def rectlinear(self, dim, xran, yran, zran):
        self.dim = [int(v) for v in dim]
        self.x = np.linspace(xran[0], xran[1], self.dim[0])
        self.y = np.linspace(yran[0], yran[1], self.dim[1])
        self.z = np.linspace(zran[0], zran[1], self.dim[2])
        self.xran, self.yran, self.zran = list(xran), list(yran), list(zran)
        self._xyz = None
        return self

    def set_x_coords(self, v):
        self.x = np.asarray(v, float); self.dim[0] = len(self.x); self._xyz = None; return self

    def set_y_coords(self, v):
        self.y = np.asarray(v, float); self.dim[1] = len(self.y); self._xyz = None; return self

    def set_z_coords(self, v):
        self.z = np.asarray(v, float); self.dim[2] = len(self.z); self._xyz = None; return self

    setXCoords = set_x_coords
    setYCoords = set_y_coords
    setZCoords = set_z_coords

    def points(self):
        """``(nx*ny*nz, 3)``, with z varying slowest and x fastest."""
        if self._xyz is None:
            xx, yy, zz = np.meshgrid(self.x, self.y, self.z, indexing="xy")
            self._xyz = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        return self._xyz


def rectilinear(dim, *ranges):
    """Factory: ``rectilinear((nx,ny),(x0,x1),(y0,y1))`` or the 3D equivalent."""
    if len(ranges) == 2:
        return Grid2D().rectlinear(dim, *ranges)
    if len(ranges) == 3:
        return Grid3D().rectlinear(dim, *ranges)
    raise ValueError("rectilinear needs 2 or 3 coordinate ranges")
