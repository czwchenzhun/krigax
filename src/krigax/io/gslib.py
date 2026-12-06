# -*- coding: utf-8 -*-
"""GSLIB point/grid file I/O (pandas is an optional dependency).

The ``line_terminator`` argument deprecated in pandas 2.0 is removed and the read delimiter
is a more robust regular expression. The core package does not import pandas; it is needed only
when this module is called.
"""
from __future__ import annotations

import numpy as np

__all__ = ["read_gslib_points", "save_gslib_points", "save_gslib_grid",
           "readGslibPoints", "saveGslibPoints", "saveGslibGrid"]


def read_gslib_points(path: str):
    """Read a GSLIB point file, returning ``(col_names, ndarray)``.

    No pandas dependency: parsing is hand-written to avoid pulling pandas into the core dependencies.
    """
    with open(path, "r", encoding="utf-8") as fi:
        fi.readline()                      # title line
        n = int(fi.readline().strip())
        names = [fi.readline().strip() for _ in range(n)]
        rows = [line.split() for line in fi if line.strip()]
    return names, np.asarray([[float(v) for v in r] for r in rows], dtype=float)


def save_gslib_points(path: str, col_names, data, comment: str = "#"):
    """Write a GSLIB point file."""
    a = np.asarray(data, dtype=float)
    with open(path, "w", encoding="utf-8") as fo:
        fo.write(comment + "\n")
        fo.write("%d\n" % len(col_names))
        for c in col_names:
            fo.write(str(c) + "\n")
        for row in a:
            fo.write(" ".join("%.10g" % v for v in row) + "\n")


def save_gslib_grid(path: str, dim, begin, step, col_names, data,
                    comment: str | None = None):
    """Write a GSLIB regular grid file."""
    a = np.asarray(data, dtype=float)
    with open(path, "w", encoding="utf-8") as fo:
        if comment is not None:
            fo.write("#" + str(comment) + "\n")
        fo.write(" ".join(str(v) for v in dim) + "\n")
        fo.write(" ".join(str(v) for v in begin) + "\n")
        fo.write(" ".join(str(v) for v in step) + "\n")
        fo.write(" ".join(str(v) for v in col_names) + "\n")
        for row in a:
            fo.write(" ".join("%.10g" % v for v in row) + "\n")


readGslibPoints = read_gslib_points
saveGslibPoints = save_gslib_points
saveGslibGrid = save_gslib_grid
