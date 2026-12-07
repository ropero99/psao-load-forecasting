"""E14.b of protocol v23: the regression with seasonal ARMA errors of (Ec. 35), proposal r21, on the SARIMAX class of
statsmodels 0.15.0.

Model of one group, hourly: E_k = theta' z_k + c0' u_k + c1 m_k + n_k with the regressors of the PSAO base (the
calendar of `assimilation.calendar_design`, the outdoor temperature at the target hour and the thermal memory
`assimilation.memory_series` at the time constant of the base fit) and errors
(1 - nu_1 B - nu_2 B^2 - nu_3 B^3)(1 - nu_24 B^24 - nu_168 B^168) n_k = (1 + omega_1 B)(1 + omega_24 B^24) zeta_k:
`SARIMAX(order=([1, 2, 3], 0, [1]), seasonal_order=([1, 7], 0, [1], 24), trend="n")`, one seasonal period of 24 h with
the weekly lag as its seventh seasonal lag (v23 pending verification: the class takes one seasonal period), no
differencing, stationarity and invertibility enforced by the class's own parameter transforms.

Estimation, exact maximum likelihood on the training block. The joint maximum over (beta, ARMA, sigma2) is reached
by maximising the profile likelihood of the seven ARMA parameters: for given ARMA parameters the exact Gaussian
likelihood is maximised in closed form by the generalised least-squares regression coefficients and the scale, both
computed from the Kalman innovations of the load and of every regressor column (the same filter, the augmented
columns of `kalman_greybox.structured_filter`, on the state-space matrices the SARIMAX class builds). The profile
maximum is the joint maximum, so nothing is approximated; the exact log-likelihood of the estimate is then evaluated by
the SARIMAX class itself (`loglik_statsmodels`, equal to the profile value). This route replaces a search over the 80
parameters by finite differences, whose cost (about 1 min per gradient on one campus group) the probe of 2026-11-26
measured as prohibitive. L-BFGS on the class's unconstrained parameters from its own start values; an optimizer that
reports no convergence is a fit failure, as in (Exp. E12).

Forecast: the fitted parameters applied to the extended series without re-estimation (`SARIMAX.filter` on the series
from the first training hour to the end, hours outside the observed load as missing): one-step, the class's one-step
prediction of each target hour (state filtered with the load up to the hour before it); day-ahead, the regression on
the calendar and the observed inputs over the horizon plus Z T^h a_o, a_o the state predicted for the origin from the
load up to the hour before it.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v23.md",
    "sections": ["E14", "Baselines"],
    "experiments": ["E14"],
    "equations": ["35"],
    "invariants": [
        "declared_orders",
        "profile_likelihood_equals_statsmodels_exact_likelihood",
        "forecasts_read_only_load_before_each_origin",
        "parameters_frozen_at_forecast_time",
    ],
}

import math
import time
import warnings

import numpy as np
from scipy import optimize

from pi5rc import assimilation as asm
from pi5rc import kalman_greybox as kg

ORDER = ((1, 2, 3), 0, (1,))
SEASONAL_ORDER = ((1, 7), 0, (1,), 24)
K_ARMA = 7  # ar.L1-L3, ma.L1, ar.S.L24, ar.S.L168, ma.S.L24
LOG_2PI = math.log(2 * math.pi)


def regressors(inputs, calendar_matrix, rho):
    """[calendar | inputs | memory at rho] over every hour (non-finite input hours carried forward) and the mask of the
    hours whose inputs are all finite."""
    raw = asm._columns(inputs)
    finite = np.all(np.isfinite(raw), axis=1)
    m = asm.memory_series(raw, rho)
    X = np.column_stack((np.asarray(calendar_matrix, dtype=float), raw, m))
    return kg._filled(X), finite


def model(y, X, *, concentrate_scale=True):
    """The declared SARIMAX of (Ec. 35) on `y` with regressors `X`."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(np.asarray(y, dtype=float), exog=np.asarray(X, dtype=float), order=ORDER,
                       seasonal_order=SEASONAL_ORDER, trend="n", concentrate_scale=concentrate_scale,
                       enforce_stationarity=True, enforce_invertibility=True)


def _matrices(mod, arma):
    """(companion first column, noise column) of the state space the SARIMAX class builds for `arma` (constrained)."""
    k = mod.k_exog
    mod.update(np.concatenate((np.zeros(k), arma)), transformed=True)
    T, R = np.asarray(mod.ssm["transition"]), np.asarray(mod.ssm["selection"])
    T = T[..., 0] if T.ndim == 3 else T
    R = R[..., 0] if R.ndim == 3 else R
    return T[:, 0].copy(), R[:, 0].copy()


def profile_loglik(mod, y, X, observed, arma):
    """(exact log-likelihood maximised over beta and sigma2 at the constrained ARMA parameters `arma`, beta, sigma2)."""
    phi, rv = _matrices(mod, np.asarray(arma, dtype=float))
    flt = kg.structured_filter(np.column_stack((np.where(observed, y, 0.0), X)), observed, phi, rv, 1.0, 0.0)
    E, F = flt["E"][observed], flt["F"][observed]
    if not np.all(np.isfinite(F)) or np.any(F <= 0):
        raise ValueError("non-positive innovation variance")
    sw = 1.0 / np.sqrt(F)
    beta = np.linalg.lstsq(E[:, 1:] * sw[:, None], E[:, 0] * sw, rcond=None)[0]
    res = E[:, 0] - E[:, 1:] @ beta
    n = len(res)
    sigma2 = float(np.mean(res * res / F))
    ll = -0.5 * (n * LOG_2PI + n * math.log(sigma2) + float(np.sum(np.log(F))) + n)
    return float(ll), beta, sigma2


def _window(y, X, fit_mask, finite):
    rows = np.flatnonzero(fit_mask)
    if not len(rows):
        raise ValueError("empty training mask")
    t0, t1 = int(rows[0]), int(rows[-1]) + 1
    observed = (np.asarray(fit_mask, bool) & np.isfinite(y) & finite)[t0:t1]
    return t0, t1, observed


def fit(y, X, fit_mask, finite=None, *, maxiter=200):
    """Exact maximum likelihood of (Ec. 35) on the training window (first to last `fit_mask` hour; other hours are
    missing observations). Returns the full parameter vector of the class (regression, ARMA, sigma2) with its names,
    the profile and the class's log-likelihood, and `converged` (False is a fit failure)."""
    clock = time.perf_counter()
    y = np.asarray(y, dtype=float)
    finite = np.ones(len(y), bool) if finite is None else np.asarray(finite, bool)
    t0, t1, observed = _window(y, X, fit_mask, finite)
    yw, Xw = np.where(observed, y[t0:t1], np.nan), X[t0:t1]
    mod = model(yw, Xw)
    k = mod.k_exog
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            start = np.asarray(mod.untransform_params(mod.start_params))[k:]
        except Exception:  # noqa: BLE001 - the class's start values are a convenience; zero ARMA is a valid start
            start = np.zeros(K_ARMA)
    if not np.all(np.isfinite(start)):
        start = np.zeros(K_ARMA)

    def constrained(z):
        return np.asarray(mod.transform_params(np.concatenate((np.zeros(k), z))))[k:]

    def objective(z):
        try:
            value = -profile_loglik(mod, yw, Xw, observed, constrained(z))[0]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e300
        return value if math.isfinite(value) else 1e300

    res = optimize.minimize(objective, start, method="L-BFGS-B", options={"maxiter": maxiter})
    arma = constrained(res.x)
    ll, beta, sigma2 = profile_loglik(mod, yw, Xw, observed, arma)
    full = model(yw, Xw, concentrate_scale=False)
    params = np.concatenate((beta, arma, [sigma2]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ll_class = float(full.loglike(params))
    return {"converged": bool(res.success) and math.isfinite(ll), "message": str(res.message),
            "iterations": int(res.nit), "params": params.tolist(), "param_names": list(full.param_names),
            "arma": dict(zip(full.param_names[k:k + K_ARMA], arma.tolist())), "sigma2": sigma2,
            "loglik": ll, "loglik_statsmodels": ll_class, "order": [list(ORDER[0]), ORDER[1], list(ORDER[2])],
            "seasonal_order": [list(SEASONAL_ORDER[0]), SEASONAL_ORDER[1], list(SEASONAL_ORDER[2]), SEASONAL_ORDER[3]],
            "t0": t0, "training_hours": int(observed.sum()), "seconds": time.perf_counter() - clock}


def filter_results(fit_record, y, X, observed=None, *, conserve_memory=True):
    """(model, filter results) of the SARIMAX class with the frozen parameters of `fit_record`, run from the first
    training hour; `observed` (default: finite load) marks the load it may read. With `conserve_memory` the filter
    keeps the forecast mean and the predicted state mean of every hour and none of the state covariances, which the
    forecasts never read (stored, they take about 6 GB for a campus group with its ~171 states)."""
    y = np.asarray(y, dtype=float)
    t0 = int(fit_record["t0"])
    obs = np.isfinite(y) if observed is None else np.asarray(observed, bool) & np.isfinite(y)
    yw, Xw = np.where(obs, y, np.nan)[t0:], np.asarray(X, dtype=float)[t0:]
    mod = model(yw, Xw, concentrate_scale=False)
    if conserve_memory:
        mod.ssm.set_conserve_memory(memory_no_filtered=True, memory_no_predicted_cov=True, memory_no_forecast_cov=True,
                                    memory_no_gain=True, memory_no_smoothing=True, memory_no_std_forecast=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.filter(np.asarray(fit_record["params"], dtype=float))
    return mod, res


def forecasts(fit_record, y, X, origins, observed=None, horizon=asm.HORIZON, *, conserve_memory=True):
    """One-step and day-ahead forecasts (origins, horizon) with the frozen parameters of `fit_record`, the filter run
    by the SARIMAX class from the first training hour; `observed` (default: finite load) marks the load it may read."""
    t0 = int(fit_record["t0"])
    Xw = np.asarray(X, dtype=float)[t0:]
    mod, res = filter_results(fit_record, y, X, observed, conserve_memory=conserve_memory)
    params = np.asarray(fit_record["params"], dtype=float)
    origins = np.asarray(origins, dtype=int) - t0
    if origins.size and origins.min() < 1:
        raise ValueError("every origin must come after the first training hour")
    targets = origins[:, None] + np.arange(horizon)
    one = np.asarray(res.forecasts)[0][targets]
    k = mod.k_exog
    beta = params[:k]
    T = np.asarray(mod.ssm["transition"])
    T = T[..., 0] if T.ndim == 3 else T
    a = np.asarray(res.predicted_state)[:, origins]  # (states, origins): data up to the hour before each origin
    day = np.empty(targets.shape)
    for h in range(horizon):
        day[:, h] = a[0] + Xw[origins + h] @ beta
        a = T @ a
    return {"one_step": one, "day_ahead": day}


def unit_arm(unit, memory_tau, *, maxiter=200):
    """E14.b of one unit (see `experiment_e10._unit`): the fit on the training block with the memory at the PSAO
    base's time constant and the test forecasts. A fit that raises or does not converge is a failure."""
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    y = load if unit["valid"] is None else np.where(unit["valid"], load, np.nan)
    out = {"fit": None, "preds": None, "error": None}
    try:
        X, finite = regressors(unit["inputs"], unit["calendar"], math.exp(-1.0 / float(memory_tau)))
        record = fit(y, X, unit["fit_mask"], finite, maxiter=maxiter)
    except (ValueError, np.linalg.LinAlgError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
        out["fit"] = {"converged": False, "seconds": None}
        return out
    record["memory_tau"] = float(memory_tau)
    out["fit"] = record
    if record["converged"]:
        clock = time.perf_counter()
        out["preds"] = forecasts(record, y, X, unit["origins"]["test"], observed=finite & np.isfinite(y))
        record["forecast_seconds"] = time.perf_counter() - clock
    return out


__all__ = ["K_ARMA", "ORDER", "SEASONAL_ORDER", "filter_results", "fit", "forecasts", "model", "profile_loglik", "regressors", "unit_arm"]
