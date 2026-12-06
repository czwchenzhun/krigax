# -*- coding: utf-8 -*-
"""Allow ``pytest`` to import the src-layout package without installing the wheel."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Tests always use float64 so that the condition number of the kriging system
# does not drift with the host configuration.
# krigax itself does not alter global precision at import time (see config.py).
import jax
jax.config.update("jax_enable_x64", True)
