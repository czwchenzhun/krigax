# krigax

**JAX-accelerated geostatistics Python package: variogram fitting → kriging → conditional simulation.**

- Pure JAX / NumPy dual backends, with `jit` / `vmap` / automatic differentiation;
  the high-level `Krigax` enables `x64` by default (can be disabled with
  `KRIGAX_X64=0`), while importing the low-level API does not alter the host's
  global JAX precision
- Variogram fitting retains all methods from the paper: `joint` / `wls` /
  `adam_wls` / `nnls` / `pso` / `cv_wls`
- High-level `Krigax` fits, predicts, and runs conditional simulation in three lines
- Strict separation of "general geostatistical methods" from "scenario-specific
  experimental code": the package contains no dataset names, fixed windows, fixed
  seeds, paper figure numbers, or output paths

> **License**: The package is released under **GPL-3.0-or-later**. See
> [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for details.
> If a permissive license is needed in the future, the interpolation modules must
> be rewritten clean-room as described in `NOTICE`.

## Repository and archive

- **Source package**: <https://github.com/czwchenzhun/krigax> (this package, a
  general-purpose geostatistics library)
- **Paper archive**: <https://github.com/czwchenzhun/anispec> (complete archive of
  data, notebooks, experimental scripts, and `krigax` source; the DEM minimal
  native pixel blocks, window manifests, bit-for-bit reconstruction scripts,
  fixed-seed synthetic field generation scripts, as well as raw long-form tables,
  candidate tables, summary reports, and verification indexes for each experiment
  are all in this repository)

---

## Installation

```bash
pip install .                 # core dependencies: jax / jaxlib / numpy / scipy
pip install ".[dev]"          # add pytest / build / twine
pip install ".[demo]"         # add matplotlib / jupyterlab for running notebooks
pip install ".[all]"          # add optional plotting and development dependencies
```

Python ≥ 3.10. Runs on CPU; JAX automatically uses the GPU when one is available.

### Demos and experimental materials

This source package contains only library code and tests. Demo notebooks,
experimental scripts, data windows, and reproduction materials are in the
`notebooks/` and `scripts/` directories of the paper archive repository
<https://github.com/czwchenzhun/anispec>; these materials are not distributed
with the wheel and are not read by the library code.

---

## Quick start

### 1. Fit → krige → conditionally simulate in three lines

```python
import numpy as np
import krigax as kx

z = np.load("my_field.npy")            # (ny, nx) regular grid field

est = kx.Krigax(model="spectral", method="joint", alpha=0.7, cell=1.0)
est.fit(z=z)                           # internally holds out disjoint evaluation points

mean, var = est.predict(query_points)  # ordinary kriging, returns mean and variance
sims = est.simulate(query_points, n_real=8)
print(est.evaluate())                  # paired improvement + absolute accuracy on independent evaluation points
```

Use the same entry point for scattered point clouds:

```python
est = kx.Krigax(model="nested_matern", method="pso", cell=1.0)
est.fit(X=coords, y=values)
```

### 2. Scattered-point interpolation (JAX backend)

```python
samples = np.column_stack([x, y, value])          # (n, d+1)
points = np.column_stack([qx, qy])

ok = kx.OK(samples)                                # backend="jax" is the default
values, variance = ok.execute(points, N=8, variogram=variogram)

idw = kx.IDW(samples)
v_idw = idw.execute(points, N=8, alpha=2)

sk = kx.SK(samples, backend="numpy")               # bit-for-bit aligned reference backend
```

`kx.interpolate(samples, points, method="ok", N=8)` is a one-shot convenience
function. For large batched grids, use `kx.run_batched(...)` to execute in chunks
of `chunk_size`; `jax.jit` / `jax.vmap` can be applied directly to the pure
function kernels in `kx.kriging.batch`.

### 3. Classical variogram fitting

```python
lags, counts = kx.empirical_curve(coords, values, n_lags=20)
builder = kx.VariogramBuilder(lags, "spherical")
gamma = builder.get_variogram()                    # callable variogram function
kx.OK(samples).execute(points, N=8, variogram=gamma)
```

Built-in models: `linear` / `power` / `gaussian` / `exponent` / `spherical` /
`matern`. `kx.calculate_omnidirectional_variogram(samples, dim=2)` returns a
`NestedVariogram` that stacks all directions, for geometric anisotropy.

### 4. Low-level API

```python
prob = kx.VariogramProblem.from_grid(z, cell=1.0)  # or from_points / from_arrays
res = kx.fit_variogram(prob, model="matern", method="wls")
mean, var = kx.krige(res.model, res.params, X_cond, z_cond, X_query)
sims = kx.sgs(res.model, res.params, X_cond, z_cond, X_query, n_real=8)
```

For more demos, see the `notebooks/` and `scripts/` directories of the paper
archive repository <https://github.com/czwchenzhun/anispec>; the public symbols
of each submodule are listed in
[`src/krigax/__init__.py`](src/krigax/__init__.py).

---

## Variogram fitting methods

| `method` | Description | Applicable models |
| --- | --- | --- |
| `joint` | Joint loss of weighted variogram residuals ⊕ leave-one-out prediction error, tunable `alpha∈[0,1]` | All |
| `wls` | Pure weighted least squares, `least_squares` + `jax.jacfwd` analytic Jacobian | All |
| `adam_wls` | Adam variogram path with `alpha=1` | All |
| `nnls` | NNLS global optimum for Shapiro–Botha / PointMass linear weights | `isos` / `shapiro_botha` / `point_mass` |
| `pso` | Nested Matérn with K=2..5, gbest PSO + top-3 local refinement | `mats` / `nested_matern` |
| `cv_wls` | K-fold cross-validation over variogram lag bins to select K | `mats` / `nested_matern` |

The model names `anis` / `isos` / `mats` correspond to AniS (anisotropic spectrum),
IsoS (isotropic spectrum), and Mats (nested Matérn) in the paper, respectively;
`spectral` / `shapiro_botha` / `nested_matern` are also available aliases.

K-selection rules `RULES`: `bestWLS` (default, without peeking at the evaluation
set) / `AIC` / `BIC` / `CV-WLS` / `oracle` (upper-bound reference only).

**`mat2` (the fixed two-structure preset) is not included in the package**.
`nested_matern` requires an explicit `K` or a search over the `ks` range by
`pso` / `cv_wls`; `K=2` is merely a valid explicit/searched instance.

### On result interpretation

Variogram fitting residuals reflect only **representational capacity**; model
quality should be judged by **absolute accuracy on independent evaluation points**.
`Krigax.evaluate()` reports both the paired improvement over a baseline and the
absolute improvement over the global mean; the two can rank models oppositely in
degenerate settings and must be reported side by side. `oracle` uses evaluation
labels and serves only as an upper bound.

With `alpha=0`, the leave-one-out prediction error is low, but sill inflation and
variogram collapse occur; it is recommended to keep `alpha≈0.7` and treat
`nugget_floor` as a safety fuse rather than a tuning parameter.

---

## Directional anisotropy

`variogram_map` returns a **half map** (azimuths cover only `[0, 90)`). For
directional anisotropy analysis, directional metrics, or directional losses, you
must use `kx.signed_variogram_map()` to obtain the full signed lag map; otherwise
half of the azimuths are missed.

---

## Running tests and packaging

```bash
pytest                     # all of tests/
python -m build            # sdist + wheel
twine check dist/*
```

The `src/` layout ensures that `tests/`, notebooks, and experimental scripts are
never included in the wheel.

---

## Citation

If used in academic research, please cite both this work and the software from
which the interpolation kernel is derived:

> Chen, Z., Long, X., & Ruan, Q. Differentiable anisotropic variogram fitting
> and kriging from non-negative spectra. Manuscript; data and reproduction
> materials: <https://github.com/czwchenzhun/anispec>.
>
> Chen, Z., & Zhong, B. (2022). TFInterpy: A high-performance spatial
> interpolation Python package. *SoftwareX*, 20, 101229.
> doi:10.1016/j.softx.2022.101229

Academic sources for the spectral density parameterization:

> Wilson, A. G., & Adams, R. P. (2013). Gaussian process kernels for
> pattern discovery and extrapolation. *ICML*.
>
> Shapiro, A., & Botha, J. D. (1991). Variogram fitting with a general
> class of conditionally nonnegative definite functions.
> *Computational Statistics & Data Analysis*, 11(1), 87–96.
>
> Huang, C., Hsing, T., & Cressie, N. (2011). Nonparametric estimation of
> the variogram and its spectrum. *Biometrika*, 98(4), 775–789.
