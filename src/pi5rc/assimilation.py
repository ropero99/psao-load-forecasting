"""Physics-structured base and the assimilated residual forecast, Eq. (30) of proposal r18.

The base of a group is E_base_k = Psi_k + a0 T_e,k + a1 m_k: a calendar term Psi_k (constant, one-hot of hour of day by
day type, and the nominal schedule where the group has one), the outdoor temperature at the target hour and the thermal
memory m_{k+1} = rho m_k + (1 - rho) T_e,k of the memory path of Eq. (26). The memory is identified on the training
block by the time-domain form of Eq. (26): an hourly output-error least-squares fit of y = c + d u + g m + nuisance with
one transient rho^k per contiguous run, profiled over a grid of time constants and refined by golden-section search
(121 values from 0.5 h to 2000 h, or 61 values up to 168 h for the synoptic variant). Four bases share the calendar:
calendar only, static temperature, identified memory and synoptic memory.

The residual e_k = E_k - E_base_k is forecast by the fixed-lag autoregression of Eq. (30) on the lags (1, 2, 3, 24, 168)
plus the mean of the previous 24 residuals, fitted by least squares on the training residuals and run recursively from
the load observed before each origin: every residual at or after the origin is replaced by its own forecast, also
inside the running mean. An origin missing any needed observation is NaN.

Ported without numerical change from the development prototype (scripts/frf_dev.py: memory, runs, the time system,
fit_time, ar_fit, assimilated_forecast, exogenous base; scripts/frf_v2.py: calendar_v2; scripts/run_frf_v2.py:
linear_components, memory_components). The log-normal prior of the prototype's fit_time is not ported (unused here).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["30"],
    "invariants": [
        "ar_recovers_lags_and_running_mean",
        "recursion_feeds_own_forecasts",
        "missing_history_gives_nan",
        "calendar_reference_cell_and_rank",
        "memory_fit_recovers_first_order_response",
    ],
}


import numpy as np

TAU_GRID = np.geomspace(0.5, 2000.0, 121)
SYNOPTIC_TAUS = np.geomspace(0.5, 168.0, 61)
LAGS = (1, 2, 3, 24, 168)
MEAN_WINDOW = 24
HORIZON = 24
DAY_TYPES = 3  # Monday-Friday, Saturday, Sunday
BASES = ("calendar", "static", "memory", "memory_synoptic")
MINIMUM_RUN = 48


def calendar(stamps):
    """One-hot of hour of day x day type for hourly datetime64 stamps, without the Monday-Friday 00:00 cell (71 cols)."""
    stamps = np.asarray(stamps).astype("datetime64[h]")
    day = stamps.astype("datetime64[D]")
    hour = (stamps - day.astype("datetime64[h]")).astype(int)
    weekday = (day.astype(int) + 3) % 7  # 0 = Monday; 1970-01-01 was a Thursday
    day_type = np.where(weekday < 5, 0, np.where(weekday == 5, 1, 2))
    cell = day_type * 24 + hour
    out = np.zeros((len(stamps), DAY_TYPES * 24))
    out[np.arange(len(stamps)), cell] = 1.0
    return out[:, 1:]


def calendar_design(stamps, schedule=None):
    """Constant, the 71 calendar columns and, when given, the nominal schedule as the last column."""
    parts = [np.ones((len(stamps), 1)), calendar(stamps)]
    if schedule is not None:
        parts.append(np.asarray(schedule, dtype=float)[:, None])
    return np.hstack(parts)


from .frequency_reading import _columns, fit_time, memory, runs  # shared with (Ec. 28)-(Ec. 29); never re-implemented here


def memory_series(u, rho):
    """The memory over every run of finite inputs, restarted at the first hour of each run; NaN elsewhere."""
    u2 = _columns(u)
    m = np.full(u2.shape, np.nan)
    for a, b in runs(np.all(np.isfinite(u2), axis=1), 1):
        m[a:b] = memory(u2[a:b], rho)
    return m[:, 0] if np.ndim(u) == 1 else m


def fit_memory(y, inputs, valid, nuisance=None, taus=TAU_GRID):
    """Time-domain fit of Eq. (26): the shared fit of frequency_reading on the hours where `valid` holds, returning
    (tau, rho, d, g, DC gain, direct share, sigma2); refuses when no valid run of MINIMUM_RUN hours exists."""
    if not runs(valid, MINIMUM_RUN):
        raise ValueError(f"the fit needs a valid run of at least {MINIMUM_RUN} hours")
    return fit_time(y, inputs, valid, nuisance, taus)


def linear_components(y, design_parts, fit_mask):
    """OLS of y on the stacked parts over the usable `fit_mask` rows; returns each part's fitted contribution."""
    y = np.asarray(y, dtype=float)
    design = np.hstack(list(design_parts.values()))
    rows = np.asarray(fit_mask, dtype=bool) & np.isfinite(y) & np.all(np.isfinite(design), axis=1)
    coef = np.linalg.lstsq(design[rows], y[rows], rcond=None)[0]
    out, at = {}, 0
    for name, part in design_parts.items():
        out[name] = part @ coef[at:at + part.shape[1]]
        at += part.shape[1]
    return out


def memory_components(fit, y, inputs, calendar_matrix, fit_mask):
    """Direct weather d u, thermal memory g m and the calendar part refitted on the training rows given the physics."""
    u2 = _columns(inputs)
    m = memory_series(u2, fit["rho"])
    direct, thermal = u2 @ np.asarray(fit["d"]), m @ np.asarray(fit["g"])
    cal = linear_components(np.asarray(y, dtype=float) - direct - thermal, {"calendar": calendar_matrix}, fit_mask)["calendar"]
    return {"calendar": cal, "weather_direct": direct, "thermal_memory": thermal}


def physics_bases(y, inputs, calendar_matrix, fit_mask):
    """The four bases of one group, each as its additive parts over every hour, and the two memory fits.

    `calendar_matrix` is `calendar_design(...)` (constant first); the memory fits take its other columns as nuisance.
    `fit_mask` marks the usable training hours (finite load and inputs)."""
    u2 = _columns(inputs)
    nuisance = calendar_matrix[:, 1:]
    fits = {"memory": fit_memory(y, u2, fit_mask, nuisance),
            "memory_synoptic": fit_memory(y, u2, fit_mask, nuisance, taus=SYNOPTIC_TAUS)}
    bases = {
        "calendar": linear_components(y, {"calendar": calendar_matrix}, fit_mask),
        "static": linear_components(y, {"calendar": calendar_matrix, "weather_direct": u2}, fit_mask),
        "memory": memory_components(fits["memory"], y, u2, calendar_matrix, fit_mask),
        "memory_synoptic": memory_components(fits["memory_synoptic"], y, u2, calendar_matrix, fit_mask),
    }
    return {"bases": bases, "fits": fits}


def base_of(parts):
    """The base as the sum of its parts, in the order they were built (the forecasts and the explanation share it)."""
    return sum(parts.values())


def ar_fit(residual, mask, lags, mean_window=None):
    """Least-squares AR coefficients of `residual` on its own `lags` (and, with `mean_window`, on the mean of the
    previous `mean_window` residuals, as the last coefficient), over hours where every term is usable."""
    e = np.asarray(residual, dtype=float)
    usable = np.asarray(mask, dtype=bool) & np.isfinite(e)
    top = max(max(lags), mean_window or 0)
    t = np.arange(top, len(e))
    ok = usable[t].copy()
    for lag in lags:
        ok &= usable[t - lag]
    columns = [e[t - lag] for lag in lags]
    if mean_window:
        filled = np.where(usable, e, 0.0)
        csum = np.concatenate(([0.0], np.cumsum(filled)))
        bad = np.concatenate(([0], np.cumsum(~usable)))
        ok &= (bad[t] - bad[t - mean_window]) == 0
        columns.append((csum[t] - csum[t - mean_window]) / mean_window)
    X = np.column_stack(columns)[ok]
    return np.linalg.lstsq(X, e[t][ok], rcond=None)[0]


def assimilated_forecast(base, y, origins, phi, lags, horizon=HORIZON, mean_window=None):
    """(origins, horizon) forecasts base + recursive AR residual started from loads observed before each origin.

    Residuals at or after the origin are their own forecasts (also inside the running mean when `mean_window` is
    given, whose coefficient is the last entry of `phi`); an origin missing a needed observation is NaN.
    """
    base, y = np.asarray(base, dtype=float), np.asarray(y, dtype=float)
    out = np.full((len(origins), horizon), np.nan)
    top = max(max(lags), mean_window or 0)
    coef = list(phi[:len(lags)])
    mean_coef = phi[len(lags)] if mean_window else 0.0
    for i, origin in enumerate(origins):
        if origin < top:
            continue
        past = y[origin - top:origin] - base[origin - top:origin]
        if not np.all(np.isfinite(past)) or not np.all(np.isfinite(base[origin:origin + horizon])):
            continue
        e = list(past)
        for h in range(horizon):
            value = sum(p * e[len(e) - lag] for p, lag in zip(coef, lags))
            if mean_window:
                value += mean_coef * sum(e[-mean_window:]) / mean_window
            e.append(value)
            out[i, h] = base[origin + h] + value
    return out


def forecasts(base, y, origins, phi, lags=LAGS, mean_window=MEAN_WINDOW, horizon=HORIZON):
    """Both modes at daily `origins`, each (origins, horizon): one-step (every target hour forecast from the load observed
    up to the hour before it) and day-ahead (the recursion run from the origin over the whole horizon)."""
    origins = np.asarray(origins, dtype=int)
    targets = origins[:, None] + np.arange(horizon)
    one = assimilated_forecast(base, y, targets.ravel(), phi, lags, 1, mean_window)[:, 0].reshape(targets.shape)
    day = assimilated_forecast(base, y, origins, phi, lags, horizon, mean_window)
    return {"one_step": one, "day_ahead": day}


__all__ = [
    "BASES", "HORIZON", "LAGS", "MEAN_WINDOW", "SYNOPTIC_TAUS", "TAU_GRID", "ar_fit", "assimilated_forecast", "base_of",
    "calendar", "calendar_design", "fit_memory", "forecasts", "linear_components", "memory", "memory_components",
    "memory_series", "physics_bases", "runs",
]
