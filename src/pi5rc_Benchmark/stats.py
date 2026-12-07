"""Metrics and significance of protocol v08: NRMSE, per-origin loss differentials, Diebold-Mariano
with the Harvey-Leybourne-Newbold correction, Holm adjustment and a moving-block bootstrap interval.

Copied from the synthetic E3 statistics of the earlier protocol so the benchmark does not depend on
the legacy module; the formulas are unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, t


def nrmse(pred, meas):
    """One hundred times RMSE divided by the mean measured energy of the evaluation block."""
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    if pred.shape != meas.shape or meas.mean() <= 0:
        raise ValueError("Predictions and measurements must match and the measured mean be positive")
    return float(100 * np.sqrt(np.mean((pred - meas) ** 2)) / meas.mean())


def origin_squared_error(pred, meas):
    """Sum of squared errors within each forecast origin; inputs have shape (origins, horizon)."""
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    if pred.shape != meas.shape or pred.ndim != 2 or not np.all(np.isfinite(pred)):
        raise ValueError("Predictions and measurements must be finite arrays of shape (origins, horizon)")
    return np.sum((pred - meas) ** 2, axis=1)


def loss_differential(pred_left, pred_right, meas):
    """Per-origin squared-error difference, left minus right; negative means the left arm is better."""
    return origin_squared_error(pred_left, meas) - origin_squared_error(pred_right, meas)


def moving_block_interval(values, *, block, repetitions, alpha, seed):
    values = np.asarray(values, float)
    n = len(values)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or not 1 <= block <= n:
        raise ValueError("Finite vector and block length within sample required")
    if repetitions < 2 or not 0 < alpha < 1:
        raise ValueError("Valid bootstrap repetitions and alpha required")
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions)
    for i in range(repetitions):
        starts = rng.integers(0, n - block + 1, size=(n + block - 1) // block)
        indices = (starts[:, None] + np.arange(block)).ravel()[:n]
        means[i] = values[indices].mean()
    return [float(x) for x in np.quantile(means, [alpha / 2, 1 - alpha / 2])]


def dm_hln(values, horizon=1):
    """Diebold-Mariano with a Bartlett HAC variance through horizon - 1 lags and the HLN correction;
    undefined variance returns (None, None)."""
    d = np.asarray(values, float)
    n = len(d)
    if d.ndim != 1 or not np.all(np.isfinite(d)) or not 1 <= horizon < n:
        raise ValueError("Finite chronological differences and 1 <= horizon < n required")
    centered = d - d.mean()
    lrv = float(centered @ centered / n)
    for lag in range(1, horizon):
        lrv += 2 * (1 - lag / horizon) * float(centered[lag:] @ centered[:-lag] / n)
    if lrv <= 0:
        return None, None
    factor = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = float(d.mean() / np.sqrt(lrv / n) * factor)
    return statistic, float(2 * t.sf(abs(statistic), df=n - 1))


def holm(p_values):
    p = np.asarray(p_values, float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm requires finite p-values in [0,1]")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adjusted.tolist()


def compare(pred_left, pred_right, meas, *, repetitions=2000, alpha=0.05, block=7, seed=0):
    """Paired comparison of two arms over the same origins: mean differential, DM statistic and p-value,
    and a block-bootstrap interval of the mean differential."""
    d = loss_differential(pred_left, pred_right, meas)
    statistic, p = dm_hln(d, 1)
    interval = moving_block_interval(d, block=min(block, len(d)), repetitions=repetitions, alpha=alpha, seed=seed)
    return {"mean_differential": float(d.mean()), "statistic": statistic, "p_value": p, "interval": interval, "origins": len(d)}


def pooled_nrmse(pred_by_group, meas_by_group):
    """NRMSE pooled over groups: the square root of the summed squared error over the summed count,
    divided by the mean measured energy of all the hours pooled (protocol v06 E3 convention)."""
    if set(pred_by_group) != set(meas_by_group) or not pred_by_group:
        raise ValueError("The same nonempty set of groups is required")
    sse = sum(float(np.sum((np.asarray(pred_by_group[g], float) - np.asarray(meas_by_group[g], float)) ** 2)) for g in pred_by_group)
    count = sum(np.asarray(meas_by_group[g]).size for g in pred_by_group)
    mean = sum(float(np.sum(meas_by_group[g])) for g in pred_by_group) / count
    return float(100 * np.sqrt(sse / count) / mean)


def paired_draw_differential(left_draws, right_draws, meas):
    """Per-origin loss differential with stochastic draws averaged WITHIN each origin (never used as
    independent origins): inputs have shape (draws, origins, horizon) and meas (origins, horizon)."""
    left, right, meas = (np.asarray(a, float) for a in (left_draws, right_draws, meas))
    if left.ndim != 3 or right.shape[1:] != left.shape[1:] or meas.shape != left.shape[1:]:
        raise ValueError("Draws must have shape (draws, origins, horizon) and match the measurements")
    return np.mean(np.sum((left - meas) ** 2, axis=2) - np.sum((right - meas) ** 2, axis=2), axis=0)


def compare_draws(left_draws, right_draws, meas, *, repetitions=2000, alpha=0.05, block=7, seed=0):
    d = paired_draw_differential(left_draws, right_draws, meas)
    statistic, p = dm_hln(d, 1)
    interval = moving_block_interval(d, block=min(block, len(d)), repetitions=repetitions, alpha=alpha, seed=seed)
    return {"mean_differential": float(d.mean()), "statistic": statistic, "p_value": p, "interval": interval, "origins": len(d)}


def _effect_size(d):
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    return float(d.mean() / sd) if sd > 0 else None


def gw_test(values, horizon=1, *, instrument="constant", window="fixed"):
    """Giacomini-White (2006) test of equal conditional predictive ability on a loss differential d_t
    (left minus right, chronological, one value per forecast origin).

    The null is E[h_{t-1} d_t] = 0 for a test function h. Statistic: n * Zbar' Omega^-1 Zbar with
    Z_t = h_{t-1} d_t (not centred, the moment is zero under the null) and Omega the Bartlett HAC
    covariance through horizon - 1 lags; asymptotically chi-square with dim(h) degrees of freedom.
    Instruments: "constant" (h = 1, the UNCONDITIONAL version: equal expected loss, df = 1) and
    "lag" (h_{t-1} = (1, d_{t-1}), conditioning on the last differential, df = 2, uses n - 1 origins).
    `window` ("fixed" or "rolling") records the finite estimation-window scheme under which the
    forecasts were produced, which is what GW's asymptotics allow (the window length stays fixed as
    n grows, so nested models are admissible); it does not alter the statistic. Returns statistic,
    p_value and effect_size (mean differential over its standard deviation, as the standardised effect
    of the DM numerator); an undefined (singular) covariance, e.g. identical forecasts, returns None."""
    d = np.asarray(values, float)
    if instrument not in ("constant", "lag"):
        raise ValueError("instrument must be 'constant' or 'lag'")
    if window not in ("fixed", "rolling"):
        raise ValueError("window must be 'fixed' or 'rolling'")
    n_total = len(d)
    if d.ndim != 1 or not np.all(np.isfinite(d)) or not 1 <= horizon < n_total:
        raise ValueError("Finite chronological differences and 1 <= horizon < n required")
    if instrument == "constant":
        z = d[:, None]
    else:
        z = np.column_stack([d[1:], d[:-1] * d[1:]])
    n, q = z.shape
    if n <= horizon:
        raise ValueError("Too few origins for the horizon")
    omega = z.T @ z / n
    for lag in range(1, horizon):
        gamma = z[lag:].T @ z[:-lag] / n
        omega += (1 - lag / horizon) * (gamma + gamma.T)
    base = {"df": q, "instrument": instrument, "window": window, "origins": n,
            "mean_differential": float(d.mean()), "effect_size": _effect_size(d)}
    eigenvalues = np.linalg.eigvalsh(omega)
    if eigenvalues.min() <= 1e-12 * max(float(eigenvalues.max()), 1e-300) or eigenvalues.max() <= 0:
        return {**base, "statistic": None, "p_value": None, "effect_size": None}
    zbar = z.mean(axis=0)
    statistic = float(n * zbar @ np.linalg.solve(omega, zbar))
    return {**base, "statistic": statistic, "p_value": float(chi2.sf(statistic, df=q))}


def equivalence_dm(values, margin, horizon=1, *, alpha=0.05):
    """Equivalence (TOST) test of the mean loss differential within +-margin: two one-sided
    Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction and the same Bartlett HAC
    variance as dm_hln. H0a: mean <= -margin (rejected by a large positive statistic_lower) and
    H0b: mean >= +margin (rejected by a large negative statistic_upper); the equivalence p-value is
    the larger of the two one-sided p-values and `equivalent` is True iff it is below alpha. The
    margin is in the units of the differential. Undefined variance returns None p-value and verdict."""
    d = np.asarray(values, float)
    n = len(d)
    if not np.isfinite(margin) or margin <= 0 or not 0 < alpha < 1:
        raise ValueError("A finite positive margin and alpha in (0,1) are required")
    if d.ndim != 1 or not np.all(np.isfinite(d)) or not 1 <= horizon < n:
        raise ValueError("Finite chronological differences and 1 <= horizon < n required")
    centered = d - d.mean()
    lrv = float(centered @ centered / n)
    for lag in range(1, horizon):
        lrv += 2 * (1 - lag / horizon) * float(centered[lag:] @ centered[:-lag] / n)
    base = {"margin": float(margin), "alpha": alpha, "origins": n, "mean_differential": float(d.mean()),
            "effect_size": _effect_size(d)}
    if lrv <= 0:
        return {**base, "statistic_lower": None, "statistic_upper": None, "p_lower": None,
                "p_upper": None, "p_value": None, "equivalent": None}
    scale = np.sqrt(lrv / n) / np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    lower, upper = float((d.mean() + margin) / scale), float((d.mean() - margin) / scale)
    p_lower, p_upper = float(t.sf(lower, df=n - 1)), float(t.cdf(upper, df=n - 1))
    p = max(p_lower, p_upper)
    return {**base, "statistic_lower": lower, "statistic_upper": upper, "p_lower": p_lower,
            "p_upper": p_upper, "p_value": p, "equivalent": bool(p < alpha)}


def lag1_autocorrelation(values):
    """Lag-1 sample autocorrelation of a chronological series, sum (d_t - m)(d_{t-1} - m) / sum (d_t - m)^2
    (protocol v23, Exp. E14, beside each decision); None without variance."""
    d = np.asarray(values, float)
    if d.ndim != 1 or len(d) < 2 or not np.all(np.isfinite(d)):
        raise ValueError("A finite chronological vector of at least two values is required")
    c = d - d.mean()
    den = float(c @ c)
    return float(c[1:] @ c[:-1] / den) if den > 0 else None


def newey_west_bandwidth(n):
    """Bartlett bandwidth of the v23 Newey-West sensitivity: the integer part of 4 (n / 100)^(2/9)."""
    return int(4 * (n / 100) ** (2 / 9))


def newey_west_noninferiority(values, margin, *, bandwidth=None):
    """The upper one-sided test of `equivalence_dm` (null: mean differential >= margin) with the long-run variance
    replaced by the Newey-West Bartlett estimate, gamma_0 + 2 sum_{j<=L} (1 - j / (L + 1)) gamma_j, L the bandwidth
    (default `newey_west_bandwidth(n)`); the HLN factor of one step and the t(n - 1) reference are kept. A sensitivity
    reported beside the decision (protocol v23, Exp. E14); undefined variance returns None p-value."""
    d = np.asarray(values, float)
    n = len(d)
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("A finite positive margin is required")
    if d.ndim != 1 or n < 2 or not np.all(np.isfinite(d)):
        raise ValueError("Finite chronological differences are required")
    lag = newey_west_bandwidth(n) if bandwidth is None else int(bandwidth)
    lag = max(0, min(lag, n - 1))
    c = d - d.mean()
    lrv = float(c @ c / n)
    for j in range(1, lag + 1):
        lrv += 2 * (1 - j / (lag + 1)) * float(c[j:] @ c[:-j] / n)
    base = {"bandwidth": lag, "long_run_variance": lrv, "margin": float(margin), "origins": n}
    if lrv <= 0:
        return {**base, "statistic_upper": None, "p_upper": None}
    statistic = float((d.mean() - margin) / np.sqrt(lrv / n) * np.sqrt((n - 1) / n))
    return {**base, "statistic_upper": statistic, "p_upper": float(t.cdf(statistic, df=n - 1))}
