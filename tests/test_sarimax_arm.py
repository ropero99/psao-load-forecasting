"""E14.b of protocol v23: the regression with seasonal ARMA errors on the SARIMAX class (pi5rc_Benchmark.sarimax_arm).

Small synthetic series; the declared campaign never runs here."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc_Benchmark import sarimax_arm as sx


def _series(n, seed=0):
    rng = np.random.default_rng(seed)
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)[:, :1]
    u = 25 + 3 * np.cos(2 * np.pi * (np.arange(n) % 24 - 15) / 24) + np.repeat(np.cumsum(rng.normal(0, 0.3, n // 24 + 1)), 24)[:n]
    X, finite = sx.regressors(u, cal, math.exp(-1 / 30.0))
    noise = np.zeros(n + 200)
    e = rng.normal(0, 0.3, n + 200)
    for k in range(200, n + 200):
        noise[k] = 0.5 * noise[k - 1] + 0.3 * noise[k - 24] + e[k] + 0.2 * e[k - 1]
    y = X @ np.array([5.0, 0.2, 0.8]) + noise[200:]
    return y, X, finite


@pytest.fixture(scope="module")
def fitted():
    n = 24 * 40
    y, X, finite = _series(n)
    fit_mask = np.arange(n) < 24 * 32
    return {"y": y, "X": X, "finite": finite, "fit_mask": fit_mask, "fit": sx.fit(y, X, fit_mask, finite), "n": n}


# declared_orders
def test_the_model_carries_the_declared_orders():
    assert sx.ORDER == ((1, 2, 3), 0, (1,)) and sx.SEASONAL_ORDER == ((1, 7), 0, (1,), 24)
    y, X, _ = _series(24 * 10)
    mod = sx.model(y, X, concentrate_scale=False)
    names = list(mod.param_names)
    assert names[3:] == ["ar.L1", "ar.L2", "ar.L3", "ma.L1", "ar.S.L24", "ar.S.L168", "ma.S.L24", "sigma2"]
    assert mod.k_states == 171 and mod.enforce_stationarity and mod.enforce_invertibility


# profile_likelihood_equals_statsmodels_exact_likelihood
def test_the_profile_likelihood_is_the_exact_likelihood_of_the_class_at_its_maximum_over_beta_and_sigma2():
    n = 24 * 12
    y, X, _ = _series(n, seed=1)
    observed = np.ones(n, bool)
    observed[[30, 31, 200]] = False
    yo = np.where(observed, y, np.nan)
    mod = sx.model(yo, X)
    arma = np.array([0.4, -0.1, 0.05, 0.2, 0.25, 0.1, -0.2])
    ll, beta, sigma2 = sx.profile_loglik(mod, yo, X, observed, arma)
    full = sx.model(yo, X, concentrate_scale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact = full.loglike(np.concatenate((beta, arma, [sigma2])))
        assert ll == pytest.approx(exact, rel=1e-9)
        for i in range(3):  # beta and sigma2 are the maximum of the class's own likelihood
            moved = beta.copy()
            moved[i] += 0.05
            assert full.loglike(np.concatenate((moved, arma, [sigma2]))) < exact
        assert full.loglike(np.concatenate((beta, arma, [sigma2 * 1.1]))) < exact


def test_the_fit_converges_and_its_likelihood_is_the_class_likelihood(fitted):
    fit = fitted["fit"]
    assert fit["converged"]
    assert fit["loglik"] == pytest.approx(fit["loglik_statsmodels"], rel=1e-9)
    assert set(fit["arma"]) == {"ar.L1", "ar.L2", "ar.L3", "ma.L1", "ar.S.L24", "ar.S.L168", "ma.S.L24"}
    assert fit["params"][1] == pytest.approx(0.2, abs=0.15) and fit["params"][2] == pytest.approx(0.8, abs=0.4)
    assert fit["training_hours"] == 24 * 32


# forecasts_read_only_load_before_each_origin
# parameters_frozen_at_forecast_time
def test_forecasts_use_only_the_load_before_each_origin_and_the_training_block(fitted):
    y, X, fit, n = fitted["y"], fitted["X"], fitted["fit"], fitted["n"]
    origins = np.arange(24 * 32, n - 23, 24)
    out = sx.forecasts(fit, y, X, origins)
    assert out["one_step"].shape == out["day_ahead"].shape == (len(origins), 24)
    o = origins[2]
    y_late = y.copy()
    y_late[o:] += 50.0
    y_mid = y.copy()
    y_mid[o + 5:] += 50.0
    later, mid = sx.forecasts(fit, y_late, X, origins), sx.forecasts(fit, y_mid, X, origins)
    assert np.array_equal(later["day_ahead"][:3], out["day_ahead"][:3])
    assert np.array_equal(mid["one_step"][2, :6], out["one_step"][2, :6])
    assert not np.allclose(mid["one_step"][2, 6:], out["one_step"][2, 6:])
    # the test block never reaches the estimate
    refit = sx.fit(y_late, X, fitted["fit_mask"], fitted["finite"])
    assert refit["params"] == pytest.approx(fit["params"], rel=1e-10)
    # day-ahead equals the class's own dynamic prediction from the origin
    mod = sx.model(y[:o + 24], X[:o + 24], concentrate_scale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.filter(np.asarray(fit["params"]))
        dyn = res.get_prediction(start=o, end=o + 23, dynamic=True).predicted_mean
    assert out["day_ahead"][2] == pytest.approx(np.asarray(dyn), rel=1e-8)


# forecast_filter_conserves_memory
def test_the_forecast_filter_keeps_no_state_covariances_and_forecasts_as_the_store_all_filter(fitted):
    """The forecast reads only the forecast mean and the predicted state; the covariances of the ~171-state filter
    at every hour cost about 6 GB per campus group (a worker of the level-C pilot was killed for memory)."""
    y, X, finite = fitted["y"], fitted["X"], fitted["finite"]
    origins = np.arange(24 * 33, 24 * 38, 24)
    _, lean = sx.filter_results(fitted["fit"], y, X, finite)
    assert lean.predicted_state_cov is None and lean.filtered_state_cov is None
    conserved = sx.forecasts(fitted["fit"], y, X, origins, observed=finite)
    stored = sx.forecasts(fitted["fit"], y, X, origins, observed=finite, conserve_memory=False)
    for mode in ("one_step", "day_ahead"):
        np.testing.assert_array_equal(conserved[mode], stored[mode])
