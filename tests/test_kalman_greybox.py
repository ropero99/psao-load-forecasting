"""Kalman grey-box comparator of (Ec. 32), proposal r19 (pi5rc.kalman_greybox).

The fast augmented filter is checked against a dense Gaussian likelihood and against a literal full-state Kalman
filter written here from (Ec. 32) (states x1, x2 and the constant states, diffuse variance KAPPA)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from pi5rc import assimilation as asm
from pi5rc import kalman_greybox as kg
from pi5rc.frequency_reading import memory

RHO, PHI, Q_M, Q_D, R = math.exp(-1 / 30.0), 0.7, 0.02, 0.05, 0.04


def _outdoor(n, rng):
    """Daily cycle plus a slow synoptic random walk, so that the memory is identifiable."""
    hour = np.arange(n)
    synoptic = np.cumsum(rng.normal(0, 0.35, n // 24 + 2))
    synoptic -= np.linspace(synoptic[0], synoptic[-1], len(synoptic))
    return 25 + 3 * np.cos(2 * np.pi * (hour % 24 - 15) / 24) + np.repeat(synoptic, 24)[:n]


def _simulate(n, X, beta, a0, a1, tau, rng, phi=PHI, q_m=Q_M, q_d=Q_D, r=R):
    """One draw of (Ec. 32) with x1 started at its steady mean and stationary noise states."""
    u = _outdoor(n, rng)
    rho = math.exp(-1 / tau)
    x1 = a1 * u[0] + rng.normal(0, math.sqrt(q_m / (1 - rho ** 2)))
    x2 = rng.normal(0, math.sqrt(q_d / (1 - phi ** 2)))
    y = np.empty(n)
    for k in range(n):
        y[k] = X[k] @ beta + a0 * u[k] + x1 + x2 + rng.normal(0, math.sqrt(r))
        x1 = rho * x1 + (1 - rho) * a1 * u[k] + rng.normal(0, math.sqrt(q_m))
        x2 = phi * x2 + rng.normal(0, math.sqrt(q_d))
    return y, u


def _literal(y, X, u, observed, rho, phi, q_m, q_d, r, a1, kappa=kg.KAPPA):
    """Literal full-state filter of (Ec. 32): returns (loglik without the first p observed innovations, one-step
    predictions, predicted (state, covariance) per hour)."""
    n, p = X.shape
    u = u.reshape(n, -1)
    a1 = np.atleast_1d(a1)
    d = 2 + p
    a = np.zeros(d)
    a[0] = a1 @ u[0]
    P = np.zeros((d, d))
    P[0, 0], P[1, 1] = q_m / (1 - rho ** 2), q_d / (1 - phi ** 2)
    P[2:, 2:] = kappa * np.eye(p)
    T = np.eye(d)
    T[0, 0], T[1, 1] = rho, phi
    Q = np.zeros((d, d))
    Q[0, 0], Q[1, 1] = q_m, q_d
    terms, preds, states = [], np.empty(n), []
    for t in range(n):
        z = np.concatenate(([1.0, 1.0], X[t]))
        preds[t] = z @ a
        states.append((a.copy(), P.copy()))
        if observed[t]:
            f = z @ P @ z + r
            v = y[t] - preds[t]
            terms.append(-0.5 * (math.log(2 * math.pi) + math.log(f) + v * v / f))
            gain = P @ z / f
            a = a + gain * v
            P = P - np.outer(gain, gain) * f
        c = np.zeros(d)
        c[0] = (1 - rho) * a1 @ u[t]
        a = T @ a + c
        P = T @ P @ T.T + Q
    return float(np.sum(terms[p:])), preds, states


# innovation_likelihood_equals_dense_gaussian
def test_innovation_likelihood_equals_the_dense_gaussian_likelihood_with_missing_hours():
    rng = np.random.default_rng(0)
    n, a1 = 60, 0.8
    u = _outdoor(n, rng)
    y = rng.normal(20, 1, n)
    observed = np.ones(n, bool)
    observed[[5, 6, 30, 47]] = False
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cov = Q_M * RHO ** lag / (1 - RHO ** 2) + Q_D * PHI ** lag / (1 - PHI ** 2) + R * np.eye(n)
    mean = a1 * memory(u, RHO)
    o = observed
    dense = stats.multivariate_normal(mean[o], cov[np.ix_(o, o)]).logpdf(y[o])
    fast = kg.innovation_loglik(np.where(o, y, np.nan), np.zeros((n, 0)), u, o, RHO, PHI, Q_M, Q_D, R, a1=[a1])[0]
    assert fast == pytest.approx(dense, rel=1e-10)


# innovation_likelihood_equals_dense_gaussian
def test_augmented_filter_equals_the_literal_full_state_filter_with_diffuse_constant_states():
    rng = np.random.default_rng(1)
    n = 400
    X = np.column_stack((np.ones(n), (np.arange(n) % 24 < 8), (np.arange(n) % 24 >= 18))).astype(float)
    y, u = _simulate(n, X, np.array([10.0, 1.0, -0.5]), 0.3, 0.9, 30.0, rng)
    Xc = np.column_stack((X, u))  # a0 as a constant state
    observed = np.ones(n, bool)
    observed[[100, 101, 250]] = False
    yo = np.where(observed, y, np.nan)
    literal, _, _ = _literal(yo, Xc, u, observed, RHO, PHI, Q_M, Q_D, R, 0.9)
    fast, _, _ = kg.innovation_loglik(yo, Xc, u, observed, RHO, PHI, Q_M, Q_D, R, a1=[0.9])
    assert fast == pytest.approx(literal, rel=1e-7)
    best, a1_hat, _ = kg.innovation_loglik(yo, Xc, u, observed, RHO, PHI, Q_M, Q_D, R)
    assert best == pytest.approx(_literal(yo, Xc, u, observed, RHO, PHI, Q_M, Q_D, R, a1_hat)[0], rel=1e-7)
    for shift in (-0.05, 0.05):  # the profiled gain is the maximum of the literal likelihood
        assert _literal(yo, Xc, u, observed, RHO, PHI, Q_M, Q_D, R, a1_hat + shift)[0] < best


# diffuse_constant_states_reproduce_gls
def test_diffuse_constant_states_reproduce_ols_when_the_dynamic_states_are_switched_off():
    rng = np.random.default_rng(2)
    n = 500
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)
    u = _outdoor(n, rng)
    m = memory(u, RHO)
    X = np.column_stack((cal, u))
    y = cal @ rng.normal(0, 1, cal.shape[1]) + 0.4 * u + 1.1 * m + rng.normal(0, 0.3, n)
    ols = np.linalg.lstsq(np.column_stack((X, m)), y, rcond=None)[0]
    # given the gain, the constant states filtered over the block are the OLS coefficients of y - a1 m on [z u]
    _, _, b = kg.innovation_loglik(y, X, u, np.ones(n, bool), RHO, 0.0, 0.0, 0.0, 0.09, a1=[ols[-1]])
    assert b == pytest.approx(ols[:-1], abs=1e-5)
    # once the first p hours identify every constant state (here a full-rank X), dropping their innovations leaves
    # the OLS gain as the profiled maximum-likelihood gain
    dense = np.column_stack((np.ones(n), u, rng.normal(0, 1, (n, 3))))
    y2 = dense @ np.array([2.0, 0.4, 1.0, -1.0, 0.5]) + 1.1 * m + rng.normal(0, 0.3, n)
    ols2 = np.linalg.lstsq(np.column_stack((dense, m)), y2, rcond=None)[0]
    _, a1, b2 = kg.innovation_loglik(y2, dense, u, np.ones(n, bool), RHO, 0.0, 0.0, 0.0, 0.09)
    assert a1[0] == pytest.approx(ols2[-1], abs=1e-5) and b2 == pytest.approx(ols2[:-1], abs=1e-5)


# missing_hour_skips_update
def test_a_missing_hour_skips_the_update_and_keeps_predicting():
    rng = np.random.default_rng(3)
    n = 50
    u = _outdoor(n, rng)
    y = rng.normal(5, 1, n)
    observed = np.ones(n, bool)
    observed[20] = False
    E, F, A = kg.filter_columns(np.where(observed, y, np.nan), np.ones((n, 1)), u, observed, RHO, PHI, Q_M, Q_D, R)
    assert np.allclose(A[21], np.array([[RHO], [PHI]]) * A[20])
    assert np.isnan(F[20]) and np.isnan(E[20, 0]) and np.all(np.isfinite(A))
    # the hour carries no information: changing its load value changes nothing
    y2 = y.copy()
    y2[20] += 100.0
    assert kg.innovation_loglik(np.where(observed, y2, np.nan), np.ones((n, 1)), u, observed, RHO, PHI, Q_M, Q_D, R)[0] == \
        pytest.approx(kg.innovation_loglik(np.where(observed, y, np.nan), np.ones((n, 1)), u, observed, RHO, PHI, Q_M, Q_D, R)[0])


@pytest.fixture(scope="module")
def simulated():
    """Two months of (Ec. 32) with the real calendar, tau = 30 h."""
    rng = np.random.default_rng(4)
    n = 24 * 70
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)
    beta = rng.normal(0, 0.3, cal.shape[1])
    beta[0] = 10.0
    y, u = _simulate(n, cal, beta, 0.2, 1.5, 30.0, rng)
    fit_mask = np.zeros(n, bool)
    fit_mask[:24 * 60] = True
    prob = kg.problem(y, u, cal, fit_mask)
    best = kg.fit(prob, (30.0, *kg.FIXED_STARTS))
    return {"y": y, "u": u, "cal": cal, "prob": prob, "fit": best, "n": n}


# maximum_likelihood_recovers_tau
def test_maximum_likelihood_recovers_tau_on_data_simulated_from_ec32(simulated):
    best = simulated["fit"]
    assert best["converged"]
    assert abs(math.log(best["tau"] / 30.0)) < math.log(1.5)  # within a factor 1.5 of the true 30 h
    assert best["phi"] == pytest.approx(PHI, abs=0.15)
    assert best["a1"][0] == pytest.approx(1.5, rel=0.3)
    assert best["loglik"] >= max(s["loglik"] for s in best["starts"] if s["success"]) - 1e-6


# profile_interval_covers_true_tau
def test_profile_interval_contains_the_true_tau(simulated):
    taus = asm.TAU_GRID[::6]
    prof = kg.profile(simulated["prob"], simulated["fit"], taus)
    low, high = prof["interval"]
    assert low <= 30.0 <= high
    assert high / low < 10
    assert prof["loglik_max"] >= simulated["fit"]["loglik"] - 1e-9
    inside = 2 * (prof["loglik_max"] - np.asarray(prof["loglik"])) <= kg.CHI2_95
    assert low == taus[inside].min() and high == taus[inside].max()


# day_ahead_reads_no_load_at_or_after_origin
def test_forecasts_match_the_literal_filter_and_read_no_load_at_or_after_the_origin(simulated):
    y, u, cal, best, n = simulated["y"], simulated["u"], simulated["cal"], simulated["fit"], simulated["n"]
    origins = np.arange(24 * 60, n - 23, 24)
    out = kg.forecasts(best, y, u, cal, 0, origins)
    assert out["one_step"].shape == out["day_ahead"].shape == (len(origins), 24)
    # one-step and day-ahead equal the literal filter's predictions with the fitted parameters
    X = np.column_stack((cal, u))
    _, preds, states = _literal(y, X, u, np.ones(n, bool), best["rho"], best["phi"], best["q_m"], best["q_d"],
                                best["r"], best["a1"][0])
    targets = origins[:, None] + np.arange(24)
    assert out["one_step"] == pytest.approx(preds[targets], rel=1e-6)
    a, _ = states[origins[1]]
    day = []
    for t in range(origins[1], origins[1] + 24):
        day.append(np.concatenate(([1.0, 1.0], X[t])) @ a)
        a = np.diag(np.concatenate(([best["rho"], best["phi"]], np.ones(X.shape[1])))) @ a
        a[0] += (1 - best["rho"]) * best["a1"][0] * u[t]
    assert out["day_ahead"][1] == pytest.approx(np.array(day), rel=1e-6)
    # perturbing the load at and after an origin changes neither its day-ahead row nor the earlier one-step hours
    o = origins[2]
    y2 = y.copy()
    y2[o + 5:] += 50.0
    y3 = y.copy()
    y3[o:] += 50.0
    again, later = kg.forecasts(best, y2, u, cal, 0, origins), kg.forecasts(best, y3, u, cal, 0, origins)
    assert np.array_equal(later["day_ahead"][:3], out["day_ahead"][:3])
    assert np.array_equal(again["one_step"][2, :6], out["one_step"][2, :6])
    assert not np.allclose(again["one_step"][2, 6:], out["one_step"][2, 6:])
    # a missing load hour before the origin is skipped, never read
    y4 = y.copy()
    y4[o - 3] = np.nan
    assert np.all(np.isfinite(kg.forecasts(best, y4, u, cal, 0, origins)["day_ahead"]))


# fit_is_the_global_maximum_of_starts_and_profile
def test_refine_never_lowers_the_likelihood_and_profile_returns_its_argmax_theta():
    rng = np.random.default_rng(7)
    n = 900
    X = asm.calendar_design(np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]"))
    beta = np.zeros(X.shape[1])
    beta[0] = 10.0
    y, u = _simulate(n, X, beta, 0.05, 0.3, 30.0, rng)
    prob = kg.problem(y, u, X, np.arange(n) < 700)
    fit = kg.fit(prob, (6.0,), maxiter=30)
    prof = kg.profile(prob, fit, np.geomspace(2, 400, 9), maxiter=30)
    assert len(prof["argmax_theta"]) == len(fit["theta"])
    assert math.exp(prof["argmax_theta"][0]) == pytest.approx(prof["argmax_tau"])
    better = kg.refine(prob, fit, prof["argmax_theta"], maxiter=60)
    assert better["loglik"] >= kg.loglik(prob, np.asarray(prof["argmax_theta"]))[0] - 1e-6
    assert better["refined_from_profile"] is True and better["converged"] in (True, False)


# ---------------------------------------------------------------------------------------------------------------
# Seasonal disturbance (Ec. 34), protocol v23 E14.a
# ---------------------------------------------------------------------------------------------------------------

# e12_behaviour_unchanged: values of the v22 code (commit 45b462c), computed before the seasonal model was added
def test_e12_likelihood_fit_and_forecasts_are_unchanged_by_the_seasonal_extension():
    rng = np.random.default_rng(11)
    n = 24 * 40
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)
    u = 25 + 3 * np.cos(2 * np.pi * (np.arange(n) % 24 - 15) / 24) + np.repeat(np.cumsum(rng.normal(0, 0.35, n // 24)), 24)
    y = 10 + cal[:, 1:] @ rng.normal(0, 0.3, cal.shape[1] - 1) + 0.2 * u + rng.normal(0, 0.3, n)
    y[[100, 400]] = np.nan
    prob = kg.problem(y, u, cal, np.arange(n) < 24 * 30)
    assert kg.loglik(prob, kg.pack(30.0, 0.6, 0.01, 0.05, 0.04))[0] == pytest.approx(-711.903256361966, rel=1e-12)
    fit = kg.fit(prob, (30.0, 48.0), maxiter=40)
    assert fit["loglik"] == pytest.approx(-630.0153548011959, rel=1e-9)
    assert fit["tau"] == pytest.approx(1.6926554526191036, rel=1e-6)
    out = kg.forecasts(fit, y, u, cal, prob["t0"], np.arange(24 * 30, n - 23, 24))
    assert float(out["one_step"].sum()) == pytest.approx(3545.24852242176, rel=1e-9)
    assert float(out["day_ahead"].sum()) == pytest.approx(3545.0858390201447, rel=1e-9)


def _literal_seasonal(y, X, u, observed, rho, coefs, q_m, q_d, r, a1, lags=(1, 24, 168), kappa=kg.KAPPA):
    """Literal full-state filter of (Ec. 34) with the lagged disturbances d_k..d_{k-167} in companion form and the
    constant states diffuse: (loglik without the first p observed innovations, one-step predictions)."""
    n, p = X.shape
    u = u.reshape(n, -1)
    a1 = np.atleast_1d(a1)
    N = max(lags)
    d = 1 + N + p
    T = np.zeros((d, d))
    T[0, 0] = rho
    for c, lag in zip(coefs, lags):
        T[1, lag] = c
    T[np.arange(2, N + 1), np.arange(1, N)] = 1.0
    T[1 + N:, 1 + N:] = np.eye(p)
    Q = np.zeros((d, d))
    Q[0, 0], Q[1, 1] = q_m, q_d
    from scipy.linalg import solve_discrete_lyapunov

    P = np.zeros((d, d))
    P[0, 0] = q_m / (1 - rho ** 2)
    P[1:1 + N, 1:1 + N] = solve_discrete_lyapunov(T[1:1 + N, 1:1 + N], Q[1:1 + N, 1:1 + N])
    P[1 + N:, 1 + N:] = kappa * np.eye(p)
    a = np.zeros(d)
    a[0] = a1 @ u[0]
    terms, preds = [], np.empty(n)
    for t in range(n):
        z = np.concatenate(([1.0, 1.0], np.zeros(N - 1), X[t]))
        preds[t] = z @ a
        if observed[t]:
            f = z @ P @ z + r
            v = y[t] - preds[t]
            terms.append(-0.5 * (math.log(2 * math.pi) + math.log(f) + v * v / f))
            gain = P @ z / f
            a = a + gain * v
            P = P - np.outer(gain, gain) * f
        a = T @ a
        a[0] += (1 - rho) * a1 @ u[t]
        P = T @ P @ T.T + Q
    return float(np.sum(terms[p:])), preds


# seasonal_reduces_to_ec32
def test_seasonal_model_reduces_to_the_e12_model_when_the_seasonal_coefficients_are_zero():
    rng = np.random.default_rng(21)
    n = 24 * 30
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)
    beta = rng.normal(0, 0.3, cal.shape[1])
    beta[0] = 10.0
    y, u = _simulate(n, cal, beta, 0.2, 1.5, 30.0, rng, phi=0.3)
    X = np.column_stack((cal, u))
    observed = np.ones(n, bool)
    observed[[50, 51, 300, 600]] = False
    yo = np.where(observed, y, np.nan)
    e12 = kg.innovation_loglik(yo, X, u, observed, RHO, 0.3, Q_M, Q_D, R)
    seasonal = kg.seasonal_innovation_loglik(yo, X, u, observed, RHO, (0.3, 0.0, 0.0), Q_M, Q_D, R)
    assert seasonal[0] == pytest.approx(e12[0], rel=1e-9)
    assert seasonal[1] == pytest.approx(e12[1], rel=1e-6) and seasonal[2] == pytest.approx(e12[2], rel=1e-6, abs=1e-6)
    # the forecasts reduce too
    params = {"rho": RHO, "phi": 0.3, "q_m": Q_M, "q_d": Q_D, "r": R, "a1": list(e12[1])}
    origins = np.arange(24 * 20, n - 23, 24)
    old = kg.forecasts(params, yo, u, cal, 0, origins)
    new = kg.seasonal_forecasts({**params, "coefs": [0.3, 0.0, 0.0]}, yo, u, cal, 0, origins)
    for mode in ("one_step", "day_ahead"):
        assert new[mode] == pytest.approx(old[mode], rel=1e-8)


# seasonal_filter_equals_literal_companion_filter
def test_seasonal_filter_equals_the_literal_companion_form_filter_with_missing_hours():
    rng = np.random.default_rng(22)
    n = 24 * 12
    X = np.column_stack((np.ones(n), (np.arange(n) % 24 < 8))).astype(float)
    u = _outdoor(n, rng)
    y = 10 + 0.3 * u + np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 0.3, n)
    observed = np.ones(n, bool)
    observed[[3, 40, 41, 200]] = False
    yo = np.where(observed, y, np.nan)
    Xc = np.column_stack((X, u))
    coefs = (0.25, -0.2, 0.3)
    literal, _ = _literal_seasonal(yo, Xc, u, observed, RHO, coefs, Q_M, Q_D, R, 0.9)
    fast = kg.seasonal_innovation_loglik(yo, Xc, u, observed, RHO, coefs, Q_M, Q_D, R, a1=[0.9])[0]
    assert fast == pytest.approx(literal, rel=1e-8)
    # no missing hour: the Chandrasekhar path alone
    full = np.ones(n, bool)
    literal2, preds = _literal_seasonal(y, Xc, u, full, RHO, coefs, Q_M, Q_D, R, 0.9)
    assert kg.seasonal_innovation_loglik(y, Xc, u, full, RHO, coefs, Q_M, Q_D, R, a1=[0.9])[0] == \
        pytest.approx(literal2, rel=1e-8)


def test_structured_filter_likelihood_equals_the_dense_gaussian_of_a_seasonal_ar():
    # d_{k+1} = 0.3 d_k + 0.2 d_{k-23} + 0.25 d_{k-167} + w: the filter's likelihood equals the exact Gaussian density
    rng = np.random.default_rng(23)
    n = 400
    phi = np.zeros(168)
    phi[[0, 23, 167]] = (0.3, 0.2, 0.25)
    from scipy.linalg import solve_discrete_lyapunov

    C = np.zeros((168, 168))
    C[0] = phi
    C[np.arange(1, 168), np.arange(167)] = 1.0
    Q = np.zeros((168, 168))
    Q[0, 0] = 0.5
    P = solve_discrete_lyapunov(C, Q)
    acov = [P[0, 0]] + [(np.linalg.matrix_power(C, k) @ P)[0, 0] for k in range(1, n)]
    cov = np.array(acov)[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))] + 0.1 * np.eye(n)
    y = rng.multivariate_normal(np.zeros(n), cov)
    observed = np.ones(n, bool)
    observed[[10, 11, 250]] = False
    flt = kg.structured_filter(np.where(observed, y, np.nan), observed, phi, np.eye(168)[0], 0.5, 0.1)
    F, E = flt["F"][observed], flt["E"][observed, 0]
    fast = -0.5 * float(np.sum(np.log(2 * np.pi * F) + E ** 2 / F))
    dense = stats.multivariate_normal(np.zeros(observed.sum()), cov[np.ix_(observed, observed)]).logpdf(y[observed])
    assert fast == pytest.approx(dense, rel=1e-9)


@pytest.fixture(scope="module")
def seasonal_toy():
    """Six weeks of (Ec. 34) with a daily and weekly disturbance, tau = 30 h."""
    rng = np.random.default_rng(24)
    n = 24 * 42
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    cal = asm.calendar_design(stamps)[:, :1]
    u = _outdoor(n, rng)
    rho = math.exp(-1 / 30.0)
    m = memory(u, rho)
    d = np.zeros(n + 168)
    for k in range(168, n + 168):
        d[k] = 0.3 * d[k - 1] + 0.25 * d[k - 24] + 0.2 * d[k - 168] + rng.normal(0, 0.2)
    y = 10 + 0.2 * u + 1.5 * m + d[168:] + rng.normal(0, 0.1, n)
    fit_mask = np.zeros(n, bool)
    fit_mask[:24 * 35] = True
    prob = kg.problem(y, u, cal, fit_mask)
    fit = kg.seasonal_fit(prob, (30.0,), maxiter=60)
    return {"y": y, "u": u, "cal": cal, "prob": prob, "fit": fit, "n": n}


# seasonal_likelihood_finite_and_maximised
def test_seasonal_likelihood_is_finite_on_a_toy_and_the_fit_reads_the_disturbance(seasonal_toy):
    fit, prob = seasonal_toy["fit"], seasonal_toy["prob"]
    assert math.isfinite(fit["loglik"]) and fit["converged"]
    assert len(fit["coefs"]) == 3 and all(abs(c) < 1 / 3 for c in fit["coefs"])
    assert sum(abs(c) for c in fit["coefs"]) < 1
    assert fit["coefs"][1] > 0.1  # the daily lag is read
    assert fit["loglik"] == pytest.approx(kg.seasonal_loglik(prob, np.asarray(fit["theta"]))[0])
    # the theta transform: coefficient = tanh(free) / 3
    theta = kg.seasonal_pack(30.0, (0.2, -0.1, 0.05), 0.01, 0.02, 0.03)
    rho, coefs, *_ , tau = kg.seasonal_unpack(theta)
    assert coefs == pytest.approx([0.2, -0.1, 0.05]) and tau == pytest.approx(30.0)
    assert math.tanh(theta[1]) / 3 == pytest.approx(0.2)


def test_seasonal_profile_and_refine_follow_the_e12_global_maximum_rule(seasonal_toy):
    prob, fit = seasonal_toy["prob"], seasonal_toy["fit"]
    prof = kg.seasonal_profile(prob, fit, np.geomspace(5, 200, 5), maxiter=20)
    assert len(prof["argmax_theta"]) == len(fit["theta"]) == 7
    assert math.exp(prof["argmax_theta"][0]) == pytest.approx(prof["argmax_tau"])
    better = kg.seasonal_refine(prob, fit, prof["argmax_theta"], maxiter=20)
    assert better["loglik"] >= kg.seasonal_loglik(prob, np.asarray(prof["argmax_theta"]))[0] - 1e-6
    assert better["refined_from_profile"] is True


def test_seasonal_forecasts_read_no_load_at_or_after_the_origin(seasonal_toy):
    y, u, cal, fit, n = (seasonal_toy[k] for k in ("y", "u", "cal", "fit", "n"))
    origins = np.arange(24 * 35, n - 23, 24)
    out = kg.seasonal_forecasts(fit, y, u, cal, 0, origins)
    assert out["one_step"].shape == out["day_ahead"].shape == (len(origins), 24)
    assert np.all(np.isfinite(out["day_ahead"]))
    o = origins[2]
    y2 = y.copy()
    y2[o + 5:] += 50.0
    y3 = y.copy()
    y3[o:] += 50.0
    again, later = kg.seasonal_forecasts(fit, y2, u, cal, 0, origins), kg.seasonal_forecasts(fit, y3, u, cal, 0, origins)
    assert np.array_equal(later["day_ahead"][:3], out["day_ahead"][:3])
    assert np.array_equal(again["one_step"][2, :6], out["one_step"][2, :6])
    assert not np.allclose(again["one_step"][2, 6:], out["one_step"][2, 6:])
    # one-step equals the literal companion-form filter's one-step prediction
    X = np.column_stack((cal, u))
    _, preds = _literal_seasonal(y, X, u, np.ones(n, bool), fit["rho"], fit["coefs"], fit["q_m"], fit["q_d"],
                                 fit["r"], fit["a1"][0])
    targets = origins[:, None] + np.arange(24)
    assert out["one_step"] == pytest.approx(preds[targets], rel=1e-6)
