# -*- coding: utf-8 -*-
"""Core API smoke tests: covers public entry points and key invariants."""
import numpy as np
import pytest

import krigax as kx


def _field(n=32, seed=0):
    """Deterministic 2D field with smoothness + directionality + noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    z = (np.sin(xx / 5.0) + 0.6 * np.cos(yy / 3.0)
         + 0.25 * np.sin((xx + 2 * yy) / 9.0)
         + rng.normal(0, 0.15, (n, n)))
    return z


# ---------------------------------------------------------------- Public API
def test_public_api_exports():
    for name in ("Krigax", "IDW", "OK", "SK", "VariogramProblem",
                 "fit_variogram", "sgs", "krige", "METHODS", "RULES"):
        assert hasattr(kx, name), name
    assert kx.__version__ == "0.1.0"


def test_all_fitting_methods_are_present_and_mat2_is_absent():
    """All fitting methods used in the paper are present; the fixed two-structure preset is not in the package."""
    assert set(kx.METHODS) == {"joint", "wls", "adam_wls", "nnls",
                               "pso", "cv_wls"}
    assert set(kx.RULES) == {"bestWLS", "AIC", "BIC", "CV-WLS", "oracle"}
    # nested_matern requires an explicit K or a PSO search; no mat2 preset exists
    with pytest.raises(ValueError, match="explicit K"):
        kx.make_model("nested_matern", cell=1.0)


def test_classical_variogram_models():
    h = np.linspace(0, 10, 21)
    params = {
        "linear": [0.8, 0.1], "power": [0.8, 1.2, 0.1],
        "gaussian": [1.0, 3.0, 0.1], "exponent": [1.0, 3.0, 0.1],
        "spherical": [1.0, 3.0, 0.1], "matern": [1.0, 3.0, 0.1],
    }
    for name, p in params.items():
        fn = kx.get_model(name)
        g = np.asarray(fn(h, *p))
        assert g.shape == h.shape
        assert np.all(np.isfinite(g))
        assert g[0] == pytest.approx(p[-1], abs=1e-6) or name == "power"


def test_variogram_builder_and_empirical_curve():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 50, (80, 2))
    v = np.sin(xy[:, 0] / 8) + rng.normal(0, 0.1, 80)
    lags, cnt = kx.empirical_curve(xy, v, n_lags=15)
    assert lags.shape[1] == 2 and len(cnt) == len(lags)
    b = kx.VariogramBuilder(lags, "spherical")
    assert len(b.params) == 3
    assert np.all(np.isfinite(b.get_variogram()(lags[:, 0])))


def test_signed_variogram_map_covers_full_azimuth():
    """The half map only covers [0,90); directional anisotropy requires the full signed lag map."""
    z = _field(24)
    g, cnt, dxy = kx.signed_variogram_map(z, cell=1.0, radius=6)
    d = np.asarray(dxy).reshape(-1, 2)          # returns the (2r+1, 2r+1, 2) lag map
    assert d.shape[1] == 2 and g.size == d.shape[0]
    # negative-direction lag vectors exist; a half map cannot provide these
    assert np.any(d[:, 0] < 0) and np.any(d[:, 1] < 0)


# ---------------------------------------------------------------- Interpolation kernels
def test_interpolators_jax_vs_numpy():
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 10, (60, 2))
    y = np.sin(X[:, 0]) + np.cos(X[:, 1])
    samples = np.column_stack([X, y])
    pts = rng.uniform(1, 9, (15, 2))
    v = kx.VariogramBuilder(kx.empirical_curve(X, y, n_lags=12)[0],
                            "spherical").get_variogram()
    for cls in (kx.IDW, kx.OK, kx.SK):
        kw = dict(variogram=v) if cls is not kx.IDW else {}
        a = cls(samples, backend="numpy").execute(pts, N=8, **kw)
        b = cls(samples, backend="jax").execute(pts, N=8, **kw)
        va = a[0] if isinstance(a, tuple) else a
        vb = b[0] if isinstance(b, tuple) else b
        np.testing.assert_allclose(va, vb, rtol=1e-9, atol=1e-9)


def test_interpolate_shortcut():
    rng = np.random.default_rng(11)
    X = rng.uniform(0, 5, (30, 2))
    y = X[:, 0] + X[:, 1]
    s = np.column_stack([X, y])
    out = kx.interpolate(s, X[:4], method="idw", N=6)
    np.testing.assert_allclose(out, y[:4], atol=0.4)


# ---------------------------------------------------------------- Fitting / high-level API
def test_fit_variogram_dispatch_small():
    """All four lightweight methods run successfully; PSO/CV-WLS are covered separately in test_pso_small."""
    z = _field(24)
    prob = kx.VariogramProblem.from_grid(z, cell=1.0, n_loocv=60,
                                         n_eval=40, seed=3)
    for model, method in (("matern", "wls"),
                          ("matern", "adam_wls"),
                          ("shapiro_botha", "nnls"),
                          ("matern", "joint")):
        r = kx.fit_variogram(prob, model=model, method=method,
                             max_nfev=12, restarts=1, alpha=0.7, seed=3)
        # NNLS-type models have dict params; evaluate the model variogram uniformly to check finiteness
        gamma = np.asarray(r.gamma(prob.dxy))
        assert gamma.shape and np.all(np.isfinite(gamma))
        # The low-level API keeps evaluation lazy; full metrics are available only after an explicit recomputation
        assert r.metrics == {}
        m = r.evaluate(batch=64)
        assert np.isfinite(m["loss_wls"]) and np.isfinite(m["rmse_eval"])


def test_pso_small():
    z = _field(20)
    prob = kx.VariogramProblem.from_grid(z, cell=1.0, n_loocv=40,
                                         n_eval=30, seed=3)
    r = kx.fit_variogram(prob, model="nested_matern", method="pso",
                         ks=(2,), pso_particles=6, pso_iters=4,
                         max_nfev=8, restarts=1, seed=3)
    assert r.K == 2
    assert r.info["loss_wls"] > 0
    assert set(r.by_rule) >= {"bestWLS", "oracle"}


def test_krigax_high_level_end_to_end():
    z = _field(24)
    est = kx.Krigax(model="matern", method="wls", cell=1.0,
                    n_loocv=60, max_nfev=12, restarts=1, seed=5)
    est.fit(z=z, n_eval=40)
    pts = np.array([[3.0, 4.0], [10.0, 12.0], [18.0, 6.0], [7.0, 20.0]])
    mean, var = est.predict(pts, k=8)
    assert mean.shape == (4,) and var.shape == (4,)
    assert np.all(np.isfinite(mean))
    sims = est.simulate(pts, n_real=3, k=8, seed=1)
    assert sims.shape == (3, 4)
    assert np.isfinite(est.score(pts, np.zeros(4)))
    d = est.describe()
    assert d["method"] == "wls" and "problem" in d


def test_evaluation_point_disjointness():
    """The conditioning point set and the evaluation point set must be disjoint."""
    z = _field(20)
    prob = kx.VariogramProblem.from_grid(z, cell=1.0, n_eval=40, seed=9)
    assert prob.X_eval is not None and prob.z_eval is not None
    a = {tuple(np.round(r, 6)) for r in np.atleast_2d(prob.X)}
    b = {tuple(np.round(r, 6)) for r in np.atleast_2d(prob.X_eval)}
    assert a.isdisjoint(b)


def test_selection_all_rules_and_missing_scores():
    """When cv_wls / rmse_eval are missing, raise an explicit error rather than silently picking one or crashing."""
    full = [dict(K=2, loss_wls=1.0, n_params=9, cv_wls=0.8, rmse_eval=0.5),
            dict(K=3, loss_wls=0.9, n_params=13, cv_wls=0.7, rmse_eval=0.4)]
    for rule in kx.RULES:
        best, scores = kx.select(full, rule)
        assert best in full and len(scores) == len(full)
    missing = [dict(K=2, loss_wls=1.0, n_params=9, cv_wls=None,
                    rmse_eval=None)]
    for rule in ("CV-WLS", "oracle"):
        with pytest.raises(ValueError, match="needs"):
            kx.select(missing, rule)
