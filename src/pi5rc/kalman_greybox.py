"""Kalman grey-box state estimator of (Ec. 32), proposal r19: the comparator of (Exp. E12); and its seasonal
extension of (Ec. 34), proposal r21: the comparator E14.a of (Exp. E14), protocol v23 (section at the end).

Model of one group, hourly:

    x1_{k+1} = rho x1_k + (1 - rho) a1' u_k + w1_k,      w1 ~ N(0, q_m)   (thermal memory scaled by its gain)
    x2_{k+1} = phi x2_k + w2_k,                          w2 ~ N(0, q_d)   (first-order disturbance)
    E_k      = beta' z_k + a0' u_k + x1_k + x2_k + v_k,  v  ~ N(0, r)

with z_k the calendar design of `pi5rc.assimilation.calendar_design` (constant, hour of day x day type, nominal
schedule where the group has one) and u_k the outdoor temperature (one column; Annex 71 cases add the mean setpoint
as a second column, so a0 and a1 are vectors over the input columns, as the memory fit of the assimilated arm).
beta and a0 are constant states with a diffuse initial variance KAPPA = 1e7 (prior mean 0). x1 starts at its steady
mean a1' u_{k0} with the stationary variance q_m / (1 - rho^2); x2 starts at 0 with q_d / (1 - phi^2).

Exact fast evaluation (no approximation of the protocol's likelihood):
- The mean of x1 is a1' m_k with m the memory of `frequency_reading.memory` (m_{k+1} = rho m_k + (1 - rho) u_k,
  m_{k0} = u_{k0}), so E_k = beta' z_k + a0' u_k + a1' m_k + s1_k + x2_k + v_k with zero-mean states s1, x2.
- The augmented (de Jong) filter runs the two-state filter on the columns [E | z u | m] at once; the full-state
  filter with the diffuse constant states is recovered exactly from its innovations: for the first m observed hours
  log p(E_1..E_m) = -1/2 [m log 2 pi + sum log F + log|I + KAPPA S_m| + c' G_m c], c = (1, -a1).
- The likelihood of the protocol leaves out the first p innovations (p = number of constant states), i.e. it is
  log p(E_1..E_n) - log p(E_1..E_p). It is quadratic in a1, so a1 is profiled out exactly (its maximum-likelihood
  value given rho, phi and the variances); L-BFGS-B searches the five transformed parameters
  (log tau with rho = exp(-1/tau), atanh phi, log q_m, log q_d, log r).
- The covariance recursion is data-free; once it reaches its fixed point the column recursion of the stretch is an
  order-2 linear recurrence (Cayley-Hamilton), run with `scipy.signal.lfilter`.
A missing load hour skips the update and keeps the prediction. Missing input hours are filled with the last observed
value (the first observed value before any) and their load hour is treated as missing.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r21.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["32", "34"],
    "invariants": [
        "innovation_likelihood_equals_dense_gaussian",
        "diffuse_constant_states_reproduce_gls",
        "maximum_likelihood_recovers_tau",
        "missing_hour_skips_update",
        "day_ahead_reads_no_load_at_or_after_origin",
        "profile_interval_covers_true_tau",
        "seasonal_reduces_to_ec32",
        "seasonal_filter_equals_literal_companion_filter",
        "seasonal_likelihood_finite_and_maximised",
    ],
}

import math
import time

import numpy as np
from scipy import optimize, stats
from scipy.signal import lfilter

from .assimilation import HORIZON, TAU_GRID
from .frequency_reading import _columns, memory

KAPPA = 1e7
FIXED_STARTS = (6.0, 48.0, 336.0)  # plus the memory time constant of the assimilated arm (E12 Parameters table)
TAU_BOUNDS = (float(TAU_GRID[0]), float(TAU_GRID[-1]))
PHI_BOUND = 3.0  # |atanh phi| <= 3, i.e. |phi| <= 0.995
VARIANCE_BOUNDS = (1e-10, 10.0)  # times the training variance of the load
CHI2_95 = float(stats.chi2.ppf(0.95, 1))
LOG_2PI = math.log(2 * math.pi)
_STEADY_TOL = 1e-15


# ---------------------------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------------------------

def unpack(theta):
    """(rho, phi, q_m, q_d, r, tau) from the transformed vector (log tau, atanh phi, log q_m, log q_d, log r)."""
    tau = math.exp(theta[0])
    return math.exp(-1.0 / tau), math.tanh(theta[1]), math.exp(theta[2]), math.exp(theta[3]), math.exp(theta[4]), tau


def pack(tau, phi, q_m, q_d, r):
    return np.array([math.log(tau), math.atanh(phi), math.log(q_m), math.log(q_d), math.log(r)])


# ---------------------------------------------------------------------------------------------------------------
# The two-state filter on many columns at once
# ---------------------------------------------------------------------------------------------------------------

def _riccati(observed, rho, phi, q_m, q_d, r):
    """Innovation variances F, gains K and the steady stretches [(s, m)]: steps s..m-1 are observed and use the
    fixed-point gain K[s]. Covariances are those of the predicted state; the start is stationary."""
    n = len(observed)
    F = np.full(n, np.nan)
    K = np.zeros((n, 2))
    p11, p12, p22 = q_m / (1 - rho * rho), 0.0, q_d / (1 - phi * phi)
    missing = np.flatnonzero(~observed)
    steady = []
    t = 0
    while t < n:
        if observed[t]:
            f = p11 + 2 * p12 + p22 + r
            k1, k2 = rho * (p11 + p12) / f, phi * (p12 + p22) / f
            n11 = rho * rho * p11 + q_m - f * k1 * k1
            n12 = rho * phi * p12 - f * k1 * k2
            n22 = phi * phi * p22 + q_d - f * k2 * k2
            F[t], K[t, 0], K[t, 1] = f, k1, k2
            tol = _STEADY_TOL * (p11 + p22 + r)
            fixed = abs(n11 - p11) <= tol and abs(n12 - p12) <= tol and abs(n22 - p22) <= tol
        else:
            n11, n12, n22 = rho * rho * p11 + q_m, rho * phi * p12, phi * phi * p22 + q_d
            fixed = False
        p11, p12, p22 = n11, n12, n22
        t += 1
        if fixed and t < n:
            nxt = missing[np.searchsorted(missing, t)] if missing.size and missing[-1] >= t else n
            if nxt > t:
                F[t:nxt] = F[t - 1]
                K[t:nxt] = K[t - 1]
                steady.append((t, int(nxt)))
                t = int(nxt)
    return F, K, steady


def _propagate(Y, observed, rho, phi, K, steady):
    """Predicted states A[t] (2 x columns) for t = 0..n of the filter E_t = Y_t - Z A_t, A_{t+1} = T A_t + K_t E_t
    (A_{t+1} = T A_t on a missing hour), started at A_0 = 0."""
    n, c = Y.shape
    A = np.empty((n + 1, 2, c))
    A[0] = 0.0
    tdiag = np.array([[rho], [phi]])
    t = 0
    for s, m in [*steady, (n, n)]:
        fast = m - s >= 3
        stop = s if fast else m
        while t < stop:
            if observed[t]:
                e = Y[t] - A[t, 0] - A[t, 1]
                A[t + 1] = tdiag * A[t] + K[t][:, None] * e
            else:
                A[t + 1] = tdiag * A[t]
            t += 1
        if not fast or s >= n:
            continue
        k = K[s]
        L = np.diag([rho, phi]) - np.outer(k, (1.0, 1.0))
        A[s + 1] = L @ A[s] + k[:, None] * Y[s]
        tr, det = L[0, 0] + L[1, 1], L[0, 0] * L[1, 1] - L[0, 1] * L[1, 0]
        g = (L - tr * np.eye(2)) @ k
        x = Y[s + 1:m]
        for i in (0, 1):  # a_t = tr a_{t-1} - det a_{t-2} + k Y_{t-1} + g Y_{t-2} for t = s+2..m
            zi = np.vstack([g[i] * Y[s] + tr * A[s + 1, i] - det * A[s, i], -det * A[s + 1, i]])
            A[s + 2:m + 1, i] = lfilter([k[i], g[i]], [1.0, -tr, det], x, axis=0, zi=zi)[0]
        t = m
    return A


def _columns_of(y, X, u, rho):
    """Rows [E | z u | m] of the augmented filter; m is the memory of the inputs from the first hour."""
    return np.column_stack((y, X, memory(u, rho)))


def filter_columns(y, X, u, observed, rho, phi, q_m, q_d, r):
    """(innovations E (n, c), F (n,), predicted states A (n + 1, 2, c)) of the augmented filter."""
    Y = _columns_of(y, X, u, rho)
    F, K, steady = _riccati(observed, rho, phi, q_m, q_d, r)
    A = _propagate(Y, observed, rho, phi, K, steady)
    return Y - A[:-1, 0] - A[:-1, 1], F, A


# ---------------------------------------------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------------------------------------------

def _window(E, F, rows, p, kappa):
    """(G, log|I + kappa S|, S, C) of the observed rows `rows`: G is the quadratic form in c = (1, -a1)."""
    Eo = E[rows]
    w = 1.0 / F[rows]
    Xt, U = Eo[:, 1:1 + p], np.column_stack((Eo[:, 0], Eo[:, 1 + p:]))
    W = U.T @ (U * w[:, None])
    if p == 0:
        return W, 0.0, None, None
    S = Xt.T @ (Xt * w[:, None])
    C = Xt.T @ (U * w[:, None])
    M = kappa * S + np.eye(p)
    sign, logdet = np.linalg.slogdet(M)
    G = W - kappa * C.T @ np.linalg.solve(M, C)
    return G, float(logdet), S, C


def _likelihood(E, F, observed, p, kappa, a1=None):
    """Innovation log-likelihood without the first p observed innovations; with `a1` None the gain is profiled out
    (its maximum-likelihood value). Returns (loglik, a1, constant-state estimate at the end)."""
    rows = np.flatnonzero(observed)
    if len(rows) <= p:
        raise ValueError("the window has no more observed hours than constant states")
    Gn, ldn, S, C = _window(E, F, rows, p, kappa)
    Gp, ldp, *_ = _window(E, F, rows[:p], p, kappa) if p else (0.0, 0.0)
    H = Gn - Gp
    if a1 is None:
        a1 = np.linalg.lstsq(H[1:, 1:], H[1:, 0], rcond=None)[0]
    c = np.concatenate(([1.0], -np.asarray(a1, dtype=float)))
    quad = float(c @ H @ c)
    ll = -0.5 * ((len(rows) - p) * LOG_2PI + float(np.sum(np.log(F[rows[p:]]))) + ldn - ldp + quad)
    b = np.linalg.solve(kappa * S + np.eye(p), kappa * C @ c) if p else np.zeros(0)
    return ll, np.asarray(a1, dtype=float), b


def innovation_loglik(y, X, u, observed, rho, phi, q_m, q_d, r, *, kappa=KAPPA, a1=None):
    """(loglik, a1, constant states at the end) of (Ec. 32) with constant states X (n, p) and inputs u (n, k); the
    first p observed innovations are left out and `a1` None profiles the gain out."""
    E, F, _ = filter_columns(y, X, u, observed, rho, phi, q_m, q_d, r)
    return _likelihood(E, F, np.asarray(observed, dtype=bool), X.shape[1], kappa, a1)


def loglik(prob, theta, a1=None):
    """(Ec. 32) innovation log-likelihood on the training window of `prob` (see `problem`) at transformed `theta`."""
    rho, phi, q_m, q_d, r, _ = unpack(theta)
    return innovation_loglik(prob["y"], prob["X"], prob["u"], prob["observed"], rho, phi, q_m, q_d, r,
                             kappa=prob["kappa"], a1=a1)


# ---------------------------------------------------------------------------------------------------------------
# Data of one group
# ---------------------------------------------------------------------------------------------------------------

def _filled(inputs):
    """Inputs with every non-finite hour carried forward from the last finite one (leading ones from the first)."""
    u = np.array(_columns(inputs), dtype=float)
    for j in range(u.shape[1]):
        col = u[:, j]
        ok = np.isfinite(col)
        if not ok.any():
            raise ValueError("an input column has no finite value")
        idx = np.where(ok, np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        idx[:np.argmax(ok)] = np.argmax(ok)
        u[:, j] = col[idx]
    return u


def problem(y, inputs, calendar_matrix, fit_mask, kappa=KAPPA):
    """The training window of one group: from the first to the last `fit_mask` hour; hours outside the mask (or with
    a non-finite load or input) are missing observations."""
    y = np.asarray(y, dtype=float)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    rows = np.flatnonzero(fit_mask)
    if not len(rows):
        raise ValueError("empty training mask")
    t0, t1 = int(rows[0]), int(rows[-1]) + 1
    raw = _columns(inputs)
    u = _filled(raw)
    X = np.column_stack((np.asarray(calendar_matrix, dtype=float), u))
    observed = (fit_mask & np.isfinite(y) & np.all(np.isfinite(raw), axis=1))[t0:t1]
    yw = np.where(observed, y[t0:t1], np.nan)
    return {"y": yw, "X": X[t0:t1], "u": u[t0:t1], "observed": observed, "kappa": kappa, "t0": t0,
            "variance": float(np.nanvar(yw[observed]))}


# ---------------------------------------------------------------------------------------------------------------
# Maximum likelihood
# ---------------------------------------------------------------------------------------------------------------

def _bounds(prob):
    v = prob["variance"]
    lo, hi = math.log(v * VARIANCE_BOUNDS[0]), math.log(v * VARIANCE_BOUNDS[1])
    return [(math.log(TAU_BOUNDS[0]), math.log(TAU_BOUNDS[1])), (-PHI_BOUND, PHI_BOUND), (lo, hi), (lo, hi), (lo, hi)]


def initial(prob, tau):
    """Start at a time constant: OLS of the load on [z u m] at that tau; the residual splits 0.3 to the observation,
    0.69 to the disturbance (phi = its lag-1 autocorrelation) and 0.01 to the memory state."""
    rho = math.exp(-1.0 / tau)
    obs = prob["observed"]
    D = np.column_stack((prob["X"], memory(prob["u"], rho)))
    coef = np.linalg.lstsq(D[obs], prob["y"][obs], rcond=None)[0]
    res = np.where(obs, prob["y"] - D @ np.where(np.isfinite(coef), coef, 0.0), np.nan)
    pair = obs[1:] & obs[:-1]
    var0 = max(float(np.nanvar(res)), prob["variance"] * 1e-6)
    phi = float(np.clip(np.corrcoef(res[1:][pair], res[:-1][pair])[0, 1], -0.9, 0.95)) if pair.sum() > 2 else 0.5
    theta = pack(tau, phi, 0.01 * var0 * (1 - rho * rho), 0.69 * var0 * (1 - phi * phi), 0.3 * var0)
    return np.clip(theta, [b[0] for b in _bounds(prob)], [b[1] for b in _bounds(prob)])


def _maximize(prob, theta0, bounds, maxiter):
    def objective(theta):
        try:
            value = -loglik(prob, theta)[0]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e300
        return value if math.isfinite(value) else 1e300
    return optimize.minimize(objective, theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})


def fit(prob, tau_starts, *, maxiter=200):
    """Maximum likelihood from every start of `tau_starts`; the best converged start is kept. `converged` False
    (no start reported convergence) is a fit failure; the best start is still reported for diagnostics."""
    clock = time.perf_counter()
    bounds = _bounds(prob)
    starts = []
    for tau0 in tau_starts:
        res = _maximize(prob, initial(prob, float(np.clip(tau0, *TAU_BOUNDS))), bounds, maxiter)
        starts.append({"tau_start": float(tau0), "success": bool(res.success), "message": str(res.message),
                       "loglik": float(-res.fun), "tau": float(math.exp(res.x[0])), "theta": res.x.tolist(),
                       "iterations": int(res.nit)})
    ok = [s for s in starts if s["success"] and s["loglik"] > -1e299]
    best = max(ok or starts, key=lambda s: s["loglik"])
    theta = np.asarray(best["theta"])
    ll, a1, b = loglik(prob, theta)
    rho, phi, q_m, q_d, r, tau = unpack(theta)
    k = prob["u"].shape[1]
    return {"converged": bool(ok), "tau": tau, "rho": rho, "phi": phi, "q_m": q_m, "q_d": q_d, "r": r,
            "a1": a1.tolist(), "a0": b[len(b) - k:].tolist(), "loglik": float(ll), "theta": theta.tolist(),
            "starts": starts, "seconds": time.perf_counter() - clock}


def refine(prob, fit_record, theta0, *, maxiter=200):
    """Protocol v21: re-optimise every parameter from `theta0` (the best profile point) and return the fit in the
    shape of `fit`, flagged `refined_from_profile`. The four-start record is kept for the report."""
    clock = time.perf_counter()
    res = _maximize(prob, np.asarray(theta0, dtype=float), _bounds(prob), maxiter)
    theta = res.x if -res.fun >= loglik(prob, np.asarray(theta0, dtype=float))[0] else np.asarray(theta0, dtype=float)
    ll, a1, b = loglik(prob, theta)
    rho, phi, q_m, q_d, r, tau = unpack(theta)
    k = prob["u"].shape[1]
    return {"converged": bool(res.success) or bool(fit_record.get("converged")), "tau": tau, "rho": rho, "phi": phi,
            "q_m": q_m, "q_d": q_d, "r": r, "a1": a1.tolist(), "a0": b[len(b) - k:].tolist(), "loglik": float(ll),
            "theta": theta.tolist(), "starts": fit_record.get("starts", []), "refined_from_profile": True,
            "start_fit": {"tau": fit_record.get("tau"), "loglik": fit_record.get("loglik")},
            "seconds": (fit_record.get("seconds") or 0.0) + time.perf_counter() - clock}


def profile(prob, best, taus=TAU_GRID, *, maxiter=100):
    """Profile log-likelihood of tau over `taus` (the other parameters re-optimised at each fixed tau, warm-started
    from the neighbouring tau, walking outwards from the maximum) and its chi-square(1) 95 % interval."""
    clock = time.perf_counter()
    taus = np.asarray(taus, dtype=float)
    bounds = _bounds(prob)[1:]
    theta_best = np.asarray(best["theta"])
    values, converged = np.full(len(taus), np.nan), np.zeros(len(taus), bool)
    thetas = [None] * len(taus)
    centre = int(np.argmin(np.abs(np.log(taus) - theta_best[0])))
    for order in (range(centre, len(taus)), range(centre - 1, -1, -1)):
        rest = theta_best[1:].copy()
        for i in order:
            log_tau = math.log(taus[i])

            def objective(z, log_tau=log_tau):
                try:
                    value = -loglik(prob, np.concatenate(([log_tau], z)))[0]
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    return 1e300
                return value if math.isfinite(value) else 1e300
            res = optimize.minimize(objective, rest, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
            values[i], converged[i], rest = -res.fun, bool(res.success), res.x
            thetas[i] = [log_tau, *res.x.tolist()]
    top = max(float(np.nanmax(values)), float(best["loglik"]))
    inside = 2 * (top - values) <= CHI2_95
    kept = taus[inside]
    first, last = (int(np.flatnonzero(inside)[0]), int(np.flatnonzero(inside)[-1])) if inside.any() else (None, None)
    return {"taus": taus.tolist(), "loglik": values.tolist(), "converged": converged.tolist(),
            "interval": [float(kept.min()), float(kept.max())] if kept.size else None,
            "at_edge": bool(inside[0] or inside[-1]),
            "contiguous": bool(first is not None and inside[first:last + 1].all()),
            "argmax_tau": float(taus[int(np.nanargmax(values))]), "loglik_max": top,
            "argmax_theta": thetas[int(np.nanargmax(values))],
            "seconds": time.perf_counter() - clock}


# ---------------------------------------------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------------------------------------------

def forecasts(params, y, inputs, calendar_matrix, start, origins, horizon=HORIZON, kappa=KAPPA, observed=None):
    """Kalman predictions at daily `origins`, each (origins, horizon). One-step: each target hour from the state
    filtered with the load up to the hour before it. Day-ahead: the `horizon` hours after the origin from the state
    filtered up to the hour before the origin, propagated with the calendar and the observed inputs. The filter runs
    from hour `start` with the fitted parameters; the constant states keep being estimated from the observed load.
    `observed` (default: finite load) marks the load hours the filter may read."""
    y = np.asarray(y, dtype=float)
    raw = _columns(inputs)
    u = _filled(raw)
    X = np.column_stack((np.asarray(calendar_matrix, dtype=float), u))[start:]
    obs = np.isfinite(y) if observed is None else np.asarray(observed, dtype=bool) & np.isfinite(y)
    obs = (obs & np.all(np.isfinite(raw), axis=1))[start:]
    yw = np.where(obs, y[start:], np.nan)
    rho, phi = params["rho"], params["phi"]
    E, F, A = filter_columns(yw, X, u[start:], obs, rho, phi, params["q_m"], params["q_d"], params["r"])
    p = X.shape[1]
    a1 = np.asarray(params["a1"], dtype=float)
    c = np.concatenate(([1.0], -a1))
    Y = _columns_of(yw, X, u[start:], rho)
    origins = np.asarray(origins, dtype=int) - start
    if origins.size and origins.min() < 1:
        raise ValueError("every origin must come after the filter start")
    targets = origins[:, None] + np.arange(horizon)
    needed = np.unique(targets)
    w = np.where(obs, 1.0 / np.where(obs, F, 1.0), 0.0)
    Xt = E[:, 1:1 + p]
    e0 = np.column_stack((np.where(obs, E[:, 0], 0.0), E[:, 1 + p:])) @ c
    S, s, at, b_at = np.zeros((p, p)), np.zeros(p), 0, {}
    for t in needed:  # constant states estimated from the observed hours before t
        rows = slice(at, t)
        S += Xt[rows].T @ (Xt[rows] * w[rows, None])
        s += Xt[rows].T @ (e0[rows] * w[rows])
        at = t
        b_at[int(t)] = np.linalg.solve(kappa * S + np.eye(p), kappa * s)
    one = np.empty(targets.shape)
    for i, j in np.ndindex(targets.shape):
        t = targets[i, j]
        one[i, j] = A[t, 0, 0] + A[t, 1, 0] + Xt[t] @ b_at[int(t)] + E[t, 1 + p:] @ a1
    day = np.empty(targets.shape)
    decay = np.vstack((rho ** np.arange(horizon), phi ** np.arange(horizon)))  # (2, horizon)
    for i, o in enumerate(origins):
        zta = decay.T @ A[o]  # (horizon, c): Z T^h A_o
        gamma = np.concatenate(([0.0], b_at[int(o)], a1))
        day[i] = zta[:, 0] + (Y[o:o + horizon] - zta)[:, 1:] @ gamma[1:]
    return {"one_step": one, "day_ahead": day}



# ---------------------------------------------------------------------------------------------------------------
# Seasonal disturbance (Ec. 34), proposal r21: the comparator E14.a of protocol v23
# ---------------------------------------------------------------------------------------------------------------
#
#     xi_{k+1} = rho xi_k + (1 - rho) a1' u_k + w_m,                                   w_m ~ N(0, q_m)
#     d_{k+1}  = phi_1 d_k + phi_24 d_{k-23} + phi_168 d_{k-167} + w_d,                 w_d ~ N(0, q_d)
#     E_k      = beta' z_k + a0' u_k + xi_k + d_k + v_k,                               v   ~ N(0, r)
#
# with each disturbance coefficient tanh(free) / 3 (protocol v23 Parameters table), so sum |phi| < 1 and d is
# stationary. The 168 lagged disturbances are carried in the state; the filter uses the observer (Harvey) companion
# form of the same AR(168) block (first column phi, ones on the superdiagonal, the noise on the first state), which is
# a similarity transform of the lagged-disturbance form of (Ec. 34) with the same first state d_k, so the process,
# the innovations and the likelihood are identical (checked against the literal lagged-disturbance filter in the
# tests). The calendar and direct weather coefficients stay diffuse constant states handled by the augmented (de Jong)
# columns of `_columns_of` and `_likelihood`, exactly as in (Ec. 32); the gain a1 is profiled out as there.
#
# `structured_filter` is the shared engine (also used by the SARIMAX arm of E14.b, whose ARMA errors have the same
# observer companion form): a stationary start (discrete Lyapunov equation), the Riccati recursion by Chandrasekhar
# rank-one updates while every hour is observed (O(states) per hour), the dense recursion after a missing hour, the
# fixed-point gain once the covariance stops moving, and the column recursion written on the first companion state
# only, a_t = sum_i phi_i a_{t-1-i} + K_{t-1-i}[i] e_{t-1-i}, which is the companion recursion unrolled exactly.

DISTURBANCE_LAGS = (1, 24, 168)
COEF_SCALE = 3.0  # each disturbance coefficient is tanh(free) / 3 (v23 Parameters table)
FREE_BOUND = 3.0  # |free| <= 3 in the search
_SEASONAL_STEADY_TOL = 1e-13


def seasonal_phi(coefs, lags=DISTURBANCE_LAGS):
    """The companion first column (phi_1 .. phi_max(lags)) of the disturbance with coefficients `coefs` at `lags`."""
    phi = np.zeros(max(lags))
    for c, lag in zip(coefs, lags):
        phi[lag - 1] += float(c)
    return phi


def seasonal_unpack(theta):
    """(rho, coefs, q_m, q_d, r, tau) from (log tau, free_1, free_24, free_168, log q_m, log q_d, log r)."""
    tau = math.exp(theta[0])
    coefs = [math.tanh(z) / COEF_SCALE for z in theta[1:4]]
    return math.exp(-1.0 / tau), coefs, math.exp(theta[4]), math.exp(theta[5]), math.exp(theta[6]), tau


def seasonal_pack(tau, coefs, q_m, q_d, r):
    return np.array([math.log(tau), *[math.atanh(COEF_SCALE * c) for c in coefs], math.log(q_m), math.log(q_d),
                     math.log(r)])


def _companion_T(A, phi, rho, o):
    """T @ A for T = [rho] (+) observer companion of `phi` (first column phi, ones on the superdiagonal); `o` is 1
    with the leading memory state, else 0. A is (states,) or (states, c)."""
    out = np.empty_like(A)
    if o:
        out[0] = rho * A[0]
    head = A[o]
    out[o:] = np.multiply.outer(phi, head)
    out[o:-1] += A[o + 1:]
    return out


def _structured_riccati(observed, P0, Qm, phi, rho, o, r, tol=_SEASONAL_STEADY_TOL):
    """Innovation variances F (n,) and prediction-form gains K (n, states), K_t = T P_t Z' / F_t, Z = e_0 (+ e_o)."""
    n, ns = len(observed), P0.shape[0]
    F = np.full(n, np.nan)
    K = np.zeros((n, ns))

    def zv(v):
        return v[0] + v[o] if o else v[0]

    def T(A):
        return _companion_T(A, phi, rho, o)

    P = P0
    t = 0
    if n and observed[0]:  # Chandrasekhar: P_1 - P_0 = -K_0 F_0 K_0' has rank one from the stationary start
        pz = P0[:, 0] + P0[:, o] if o else P0[:, 0].copy()
        F[0] = zv(pz) + r
        K[0] = T(pz) / F[0]
        W, M = K[0].copy(), -F[0]
        ws, ms = [W], [M]
        t = 1
        steady = False
        while t < n and observed[t]:
            zw = zv(W)
            F[t] = F[t - 1] + M * zw * zw
            K[t] = (K[t - 1] * F[t - 1] + T(W) * (M * zw)) / F[t]
            M_next = M + M * M * zw * zw / F[t - 1]
            W = T(W) - K[t] * zw
            M = M_next
            t += 1
            if abs(M) * float(W @ W) <= tol * F[t - 1]:
                steady = True
                break
            ws.append(W)
            ms.append(M)
        if steady:
            stop = t
            while stop < n and observed[stop]:
                stop += 1
            F[t:stop], K[t:stop] = F[t - 1], K[t - 1]
            t = stop
        if t >= n:
            return F, K
        Wa = np.asarray(ws)
        P = P0 + (Wa * np.asarray(ms)[:, None]).T @ Wa  # P_t = P_0 + sum of the rank-one increments
    while t < n:  # dense recursion from the first missing hour on
        TP = T(P)
        Pn = T(TP.T).T + Qm
        if observed[t]:
            pz = P[:, 0] + P[:, o] if o else P[:, 0].copy()
            f = zv(pz) + r
            k = T(pz) / f
            Pn = Pn - f * np.outer(k, k)
            F[t], K[t] = f, k
            fixed = float(np.max(np.abs(Pn - P))) <= tol * max(float(np.max(np.abs(P))), r)
        else:
            fixed = False
        P = 0.5 * (Pn + Pn.T)
        t += 1
        if fixed:
            stop = t
            while stop < n and observed[stop]:
                stop += 1
            F[t:stop], K[t:stop] = F[t - 1], K[t - 1]
            t = stop
    return F, K


def structured_filter(Y, observed, phi, rv, q, r, *, rho=None, q_m=None):
    """Kalman filter of the columns Y (n, c) (or (n,)) for the state [memory (when `rho` is given)] + an observer
    companion block of first column `phi` with noise q rv rv', observation Z = e_0 (+ e_memory) and variance `r`;
    stationary start, A_0 = 0. A missing hour skips the update and keeps the prediction.
    Returns {"E": innovations (n, c), "F": (n,), "K": gains (n, states), "a": first companion state (n + 1, c),
    "m": memory state (n + 1, c) or None, ...} for the likelihood and the forecasts."""
    from scipy.linalg import solve_discrete_lyapunov

    Y2 = np.asarray(Y, dtype=float)
    Y2 = Y2[:, None] if Y2.ndim == 1 else Y2
    observed = np.asarray(observed, dtype=bool)
    phi, rv = np.asarray(phi, dtype=float), np.asarray(rv, dtype=float)
    n, c = Y2.shape
    N = len(phi)
    o = 0 if rho is None else 1
    ns = o + N
    C = np.zeros((N, N))
    C[:, 0] = phi
    C[np.arange(N - 1), np.arange(1, N)] = 1.0
    Qh = q * np.outer(rv, rv)
    P0 = np.zeros((ns, ns))
    P0[o:, o:] = solve_discrete_lyapunov(C, Qh)
    P0[o:, o:] = 0.5 * (P0[o:, o:] + P0[o:, o:].T)
    Qm = np.zeros((ns, ns))
    Qm[o:, o:] = Qh
    if o:
        P0[0, 0], Qm[0, 0] = q_m / (1 - rho * rho), q_m
    F, K = _structured_riccati(observed, P0, Qm, phi, rho, o, r)
    # Kw[t, j] = K_{t-N+j}[o + N-1-j]: the weight of e_{t-N+j} in a_t (zero before the start)
    s = np.arange(n + 1)[:, None] - N + np.arange(N)[None, :]
    Kw = np.where(s >= 0, K[np.clip(s, 0, n - 1), o + N - 1 - np.arange(N)[None, :]], 0.0) if n else np.zeros((1, N))
    phiR = phi[::-1].copy()
    Ap = np.zeros((n + N + 1, c))  # Ap[N + t] = a_t
    Ep = np.zeros((n + N, c))  # Ep[N + t] = e_t on observed hours, 0 on missing ones
    mm = np.zeros((n + 1, c)) if o else None
    E = np.empty((n, c))
    for t in range(n):
        pred = Ap[N + t] + mm[t] if o else Ap[N + t]
        e = Y2[t] - pred
        E[t] = e
        if observed[t]:
            Ep[N + t] = e
            if o:
                mm[t + 1] = rho * mm[t] + K[t, 0] * e
        elif o:
            mm[t + 1] = rho * mm[t]
        Ap[N + t + 1] = phiR @ Ap[t + 1:t + 1 + N] + Kw[t + 1] @ Ep[t + 1:t + 1 + N]
    return {"E": E, "F": F, "K": K, "Kw": Kw, "Ap": Ap, "Ep": Ep, "m": mm, "a": Ap[N:], "N": N, "o": o,
            "phi": phi, "rho": rho, "observed": observed}


def free_run(flt, origin, horizon):
    """Z T^h A_origin for h = 0..horizon-1 (horizon, c): the predictions of the filtered state at `origin` (data up to
    origin - 1) propagated without any later update."""
    N, o, rho = flt["N"], flt["o"], flt["rho"]
    phiR = flt["phi"][::-1]
    c = flt["Ap"].shape[1]
    buf_a = np.vstack((flt["Ap"][origin:origin + N], np.zeros((horizon, c))))
    buf_e = np.vstack((flt["Ep"][origin:origin + N], np.zeros((horizon, c))))
    out = np.empty((horizon, c))
    for h in range(horizon):
        buf_a[N + h] = phiR @ buf_a[h:h + N] + flt["Kw"][origin + h] @ buf_e[h:h + N]
        out[h] = buf_a[N + h]
    if o:
        out += (rho ** np.arange(horizon))[:, None] * flt["m"][origin]
    return out


def seasonal_filter_columns(y, X, u, observed, rho, coefs, q_m, q_d, r, lags=DISTURBANCE_LAGS):
    """The structured filter of (Ec. 34) on the augmented columns [E | z u | m]."""
    Y = _columns_of(y, X, u, rho)
    phi = seasonal_phi(coefs, lags)
    return structured_filter(Y, observed, phi, np.eye(len(phi))[0], q_d, r, rho=rho, q_m=q_m)


def seasonal_innovation_loglik(y, X, u, observed, rho, coefs, q_m, q_d, r, *, lags=DISTURBANCE_LAGS, kappa=KAPPA,
                               a1=None):
    """(loglik, a1, constant states at the end) of (Ec. 34): as `innovation_loglik`, with the disturbance carrying
    the coefficients `coefs` at `lags`."""
    observed = np.asarray(observed, dtype=bool)
    flt = seasonal_filter_columns(y, X, u, observed, rho, coefs, q_m, q_d, r, lags)
    return _likelihood(flt["E"], flt["F"], observed, X.shape[1], kappa, a1)


def seasonal_loglik(prob, theta, a1=None):
    """(Ec. 34) innovation log-likelihood on the training window of `prob` (see `problem`) at transformed `theta`."""
    rho, coefs, q_m, q_d, r, _ = seasonal_unpack(theta)
    return seasonal_innovation_loglik(prob["y"], prob["X"], prob["u"], prob["observed"], rho, coefs, q_m, q_d, r,
                                      kappa=prob["kappa"], a1=a1)


def _seasonal_bounds(prob):
    v = prob["variance"]
    lo, hi = math.log(v * VARIANCE_BOUNDS[0]), math.log(v * VARIANCE_BOUNDS[1])
    return [(math.log(TAU_BOUNDS[0]), math.log(TAU_BOUNDS[1])), *[(-FREE_BOUND, FREE_BOUND)] * 3,
            (lo, hi), (lo, hi), (lo, hi)]


def seasonal_initial(prob, tau, lags=DISTURBANCE_LAGS):
    """Start at a time constant: OLS of the load on [z u m] at that tau; the residual's least-squares AR on `lags`
    gives the coefficients (clipped to |0.3|), the residual variance splits 0.3 to the observation, 0.69 times the
    unexplained share to the disturbance and 0.01 to the memory state."""
    rho = math.exp(-1.0 / tau)
    obs = prob["observed"]
    D = np.column_stack((prob["X"], memory(prob["u"], rho)))
    coef = np.linalg.lstsq(D[obs], prob["y"][obs], rcond=None)[0]
    res = np.where(obs, prob["y"] - D @ np.where(np.isfinite(coef), coef, 0.0), np.nan)
    var0 = max(float(np.nanvar(res)), prob["variance"] * 1e-6)
    top = max(lags)
    t = np.arange(top, len(res))
    ok = obs[t].copy()
    for lag in lags:
        ok &= obs[t - lag]
    coefs, share = [0.3, 0.0, 0.0], 1.0
    if ok.sum() > 3 * len(lags):
        A = np.column_stack([res[t - lag] for lag in lags])[ok]
        b = res[t][ok]
        ar = np.linalg.lstsq(A, b, rcond=None)[0]
        coefs = [float(np.clip(a, -0.3, 0.3)) for a in ar]
        share = float(np.clip(np.var(b - A @ np.asarray(coefs)) / max(np.var(b), 1e-300), 0.01, 1.0))
    theta = seasonal_pack(tau, coefs, 0.01 * var0 * (1 - rho * rho), 0.69 * var0 * share, 0.3 * var0)
    bounds = _seasonal_bounds(prob)
    return np.clip(theta, [b[0] for b in bounds], [b[1] for b in bounds])


def _seasonal_objective(prob):
    def objective(theta):
        try:
            value = -seasonal_loglik(prob, theta)[0]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e300
        return value if math.isfinite(value) else 1e300
    return objective


def _seasonal_record(prob, theta):
    ll, a1, b = seasonal_loglik(prob, theta)
    rho, coefs, q_m, q_d, r, tau = seasonal_unpack(theta)
    k = prob["u"].shape[1]
    return {"tau": tau, "rho": rho, "coefs": coefs, "phi": coefs[0], "q_m": q_m, "q_d": q_d, "r": r,
            "a1": a1.tolist(), "a0": b[len(b) - k:].tolist(), "loglik": float(ll), "theta": list(map(float, theta))}


def seasonal_fit(prob, tau_starts, *, maxiter=200):
    """Maximum likelihood of (Ec. 34) from every start of `tau_starts`, as `fit`: the best converged start is kept and
    `converged` False (no start converged) is a fit failure."""
    clock = time.perf_counter()
    bounds = _seasonal_bounds(prob)
    objective = _seasonal_objective(prob)
    starts = []
    for tau0 in tau_starts:
        res = optimize.minimize(objective, seasonal_initial(prob, float(np.clip(tau0, *TAU_BOUNDS))), method="L-BFGS-B",
                                bounds=bounds, options={"maxiter": maxiter})
        starts.append({"tau_start": float(tau0), "success": bool(res.success), "message": str(res.message),
                       "loglik": float(-res.fun), "tau": float(math.exp(res.x[0])), "theta": res.x.tolist(),
                       "iterations": int(res.nit)})
    ok = [s for s in starts if s["success"] and s["loglik"] > -1e299]
    best = max(ok or starts, key=lambda s: s["loglik"])
    return {"converged": bool(ok), **_seasonal_record(prob, np.asarray(best["theta"])), "starts": starts,
            "seconds": time.perf_counter() - clock}


def seasonal_refine(prob, fit_record, theta0, *, maxiter=200):
    """As `refine`: re-optimise every parameter of (Ec. 34) from `theta0` (the best profile point)."""
    clock = time.perf_counter()
    theta0 = np.asarray(theta0, dtype=float)
    res = optimize.minimize(_seasonal_objective(prob), theta0, method="L-BFGS-B", bounds=_seasonal_bounds(prob),
                            options={"maxiter": maxiter})
    theta = res.x if -res.fun >= seasonal_loglik(prob, theta0)[0] else theta0
    return {"converged": bool(res.success) or bool(fit_record.get("converged")), **_seasonal_record(prob, theta),
            "starts": fit_record.get("starts", []), "refined_from_profile": True,
            "start_fit": {"tau": fit_record.get("tau"), "loglik": fit_record.get("loglik")},
            "seconds": (fit_record.get("seconds") or 0.0) + time.perf_counter() - clock}


def seasonal_profile(prob, best, taus=TAU_GRID, *, maxiter=100):
    """As `profile`, for (Ec. 34): the profile log-likelihood of tau over `taus` and its chi-square(1) 95 % interval."""
    clock = time.perf_counter()
    taus = np.asarray(taus, dtype=float)
    bounds = _seasonal_bounds(prob)[1:]
    theta_best = np.asarray(best["theta"])
    objective = _seasonal_objective(prob)
    values, converged = np.full(len(taus), np.nan), np.zeros(len(taus), bool)
    thetas = [None] * len(taus)
    centre = int(np.argmin(np.abs(np.log(taus) - theta_best[0])))
    for order in (range(centre, len(taus)), range(centre - 1, -1, -1)):
        rest = theta_best[1:].copy()
        for i in order:
            log_tau = math.log(taus[i])
            res = optimize.minimize(lambda z, log_tau=log_tau: objective(np.concatenate(([log_tau], z))), rest,
                                    method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
            values[i], converged[i], rest = -res.fun, bool(res.success), res.x
            thetas[i] = [log_tau, *res.x.tolist()]
    top = max(float(np.nanmax(values)), float(best["loglik"]))
    inside = 2 * (top - values) <= CHI2_95
    kept = taus[inside]
    first, last = (int(np.flatnonzero(inside)[0]), int(np.flatnonzero(inside)[-1])) if inside.any() else (None, None)
    return {"taus": taus.tolist(), "loglik": values.tolist(), "converged": converged.tolist(),
            "interval": [float(kept.min()), float(kept.max())] if kept.size else None,
            "at_edge": bool(inside[0] or inside[-1]),
            "contiguous": bool(first is not None and inside[first:last + 1].all()),
            "argmax_tau": float(taus[int(np.nanargmax(values))]), "loglik_max": top,
            "argmax_theta": thetas[int(np.nanargmax(values))],
            "seconds": time.perf_counter() - clock}


def seasonal_forecasts(params, y, inputs, calendar_matrix, start, origins, horizon=HORIZON, kappa=KAPPA,
                       observed=None, lags=DISTURBANCE_LAGS):
    """Kalman predictions of (Ec. 34) at daily `origins`, each (origins, horizon), with the conventions of
    `forecasts`: one-step from the state filtered up to the hour before each target, day-ahead from the state filtered
    up to the hour before the origin, propagated with the calendar and the observed inputs."""
    y = np.asarray(y, dtype=float)
    raw = _columns(inputs)
    u = _filled(raw)
    X = np.column_stack((np.asarray(calendar_matrix, dtype=float), u))[start:]
    obs = np.isfinite(y) if observed is None else np.asarray(observed, dtype=bool) & np.isfinite(y)
    obs = (obs & np.all(np.isfinite(raw), axis=1))[start:]
    yw = np.where(obs, y[start:], np.nan)
    rho = params["rho"]
    flt = seasonal_filter_columns(yw, X, u[start:], obs, rho, params["coefs"], params["q_m"], params["q_d"],
                                  params["r"], lags)
    E, F = flt["E"], flt["F"]
    p = X.shape[1]
    a1 = np.asarray(params["a1"], dtype=float)
    c = np.concatenate(([1.0], -a1))
    Y = _columns_of(yw, X, u[start:], rho)
    origins = np.asarray(origins, dtype=int) - start
    if origins.size and origins.min() < 1:
        raise ValueError("every origin must come after the filter start")
    targets = origins[:, None] + np.arange(horizon)
    needed = np.unique(targets)
    w = np.where(obs, 1.0 / np.where(obs, F, 1.0), 0.0)
    Xt = E[:, 1:1 + p]
    e0 = np.column_stack((np.where(obs, E[:, 0], 0.0), E[:, 1 + p:])) @ c
    S, s, at, b_at = np.zeros((p, p)), np.zeros(p), 0, {}
    for t in needed:  # constant states estimated from the observed hours before t
        rows = slice(at, t)
        S += Xt[rows].T @ (Xt[rows] * w[rows, None])
        s += Xt[rows].T @ (e0[rows] * w[rows])
        at = t
        b_at[int(t)] = np.linalg.solve(kappa * S + np.eye(p), kappa * s)
    za = flt["a"] + flt["m"]  # Z A_t per column
    one = np.empty(targets.shape)
    for i, j in np.ndindex(targets.shape):
        t = targets[i, j]
        one[i, j] = za[t, 0] + Xt[t] @ b_at[int(t)] + E[t, 1 + p:] @ a1
    day = np.empty(targets.shape)
    for i, o in enumerate(origins):
        zta = free_run(flt, int(o), horizon)  # (horizon, c): Z T^h A_o
        gamma = np.concatenate((b_at[int(o)], a1))
        day[i] = zta[:, 0] + (Y[o:o + horizon] - zta)[:, 1:] @ gamma
    return {"one_step": one, "day_ahead": day}


__all__ = [
    "CHI2_95", "DISTURBANCE_LAGS", "FIXED_STARTS", "KAPPA", "filter_columns", "fit", "forecasts", "free_run", "initial",
    "innovation_loglik", "loglik", "pack", "problem", "profile", "seasonal_filter_columns", "seasonal_fit",
    "seasonal_forecasts", "seasonal_initial", "seasonal_innovation_loglik", "seasonal_loglik", "seasonal_pack",
    "seasonal_phi", "seasonal_profile", "seasonal_refine", "seasonal_unpack", "structured_filter", "unpack",
]
