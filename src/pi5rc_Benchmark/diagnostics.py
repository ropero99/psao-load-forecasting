"""Free output head, residual structure and identifiability diagnostics of protocol v08 (E3, E4)."""

from __future__ import annotations

import numpy as np

from pi5rc.fit_real import BOUND_RELATIVE_TOLERANCE, PARAMETER_ORDER
from pi5rc.loss_prior import conductance_shares, time_constant

from .stats import moving_block_interval

HEAD_DEGREE = 4
# v17 E3 identifiability rule: the fitted PHYSICAL parameters (the mass capacitance, the five conductances and the gain
# intensity), each within 1 per cent of an endpoint of its range, the mass capacitance within the absolute 1e-6.
PHYSICAL_PARAMETERS = PARAMETER_ORDER[:7]  # h_em, h_ms, h_is, h_w, h_ve, c_m, kappa; a, b, c, d are the free state filter
C_M_ABSOLUTE_TOLERANCE = 1e-6


def _head_features(outdoor, occupancy, centre, scale):
    z = (np.asarray(outdoor, float) - centre) / scale
    o = np.asarray(occupancy, float)
    powers = np.column_stack([z**k for k in range(HEAD_DEGREE + 1)])
    return np.column_stack([powers * (1 - o)[:, None], powers * o[:, None]])


def free_head_predictions(energy, outdoor, occupancy, train):
    """Free output head (E3 arm two): energy predicted directly from the same two inputs, the outdoor
    temperature and o_k, by a polynomial of degree 4 in the temperature for each state of o_k (ten
    coefficients, close to the eleven free parameters of the physics arm), by least squares on the
    training block, clipped at zero. Returns the prediction over the whole series."""
    outdoor = np.asarray(outdoor, float)
    centre, scale = float(outdoor[train].mean()), float(outdoor[train].std()) or 1.0
    x = _head_features(outdoor, occupancy, centre, scale)
    coef, *_ = np.linalg.lstsq(x[train], np.asarray(energy, float)[train], rcond=None)
    return np.maximum(x @ coef, 0.0)


def hourly_acf(residual, lag):
    """Autocorrelation of an hourly residual series at `lag` hours."""
    r = np.asarray(residual, float)
    r = r - r.mean()
    denom = float(r @ r)
    if denom <= 0 or not 1 <= lag < r.size:
        raise ValueError("A nonconstant residual and 1 <= lag < length are required")
    return float(r[lag:] @ r[:-lag] / denom)


def acf_interval(residual, lag, *, repetitions=500, seed=0, block=24 * 7):
    """Moving-block bootstrap interval of the autocorrelation at `lag` (blocks of a week)."""
    r = np.asarray(residual, float)
    rng = np.random.default_rng(seed)
    n = r.size
    block = min(block, n)
    values = []
    for _ in range(repetitions):
        starts = rng.integers(0, n - block + 1, size=(n + block - 1) // block)
        sample = (starts[:, None] + np.arange(block)).ravel()[:n]
        values.append(hourly_acf(r[sample], lag))
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def identifiability(fits_by_group):
    """Per group: the fraction of fits that failed or left a fitted physical parameter at a bound
    (within 1 per cent), and whether at least half did, which makes the arm unidentifiable (v08, E3)."""
    out = {}
    for group, fits in fits_by_group.items():
        bad = [(not f.get("success", False)) or bool(f.get("at_bound")) for f in fits]
        fraction = float(np.mean(bad)) if bad else 1.0
        out[group] = {"bad_fraction": fraction, "identifiable": fraction < 0.5, "tolerance": BOUND_RELATIVE_TOLERANCE}
    return out


def physical_at_bound(fit):
    """The physical parameters of one `fit_real.fit_group` result at a bound of its range (v17, E3): within the relative
    tolerance of 1 per cent of an endpoint, the mass capacitance alone within the absolute tolerance of 1e-6. The
    coefficients of the free affine state filter are not physical parameters and are never counted."""
    lo, hi = (np.asarray(b, float) for b in fit["bounds"])
    out = []
    for name in PHYSICAL_PARAMETERS:
        i = PARAMETER_ORDER.index(name)
        x = float(fit["parameters"][name])
        if name == "c_m":
            near = abs(x - lo[i]) <= C_M_ABSOLUTE_TOLERANCE or abs(x - hi[i]) <= C_M_ABSOLUTE_TOLERANCE
        else:
            near = bool(np.isclose(x, lo[i], rtol=BOUND_RELATIVE_TOLERANCE, atol=0) or np.isclose(x, hi[i], rtol=BOUND_RELATIVE_TOLERANCE, atol=0))
        if near:
            out.append(name)
    return out


def fit_unidentifiable(fit):
    """True when one fit fails under the identifiability rule of v17 E3: it did not succeed, gave no parameters, or left
    a physical parameter at a bound (`physical_at_bound`)."""
    if not fit.get("success", False) or "parameters" not in fit or "bounds" not in fit:
        return True
    return bool(physical_at_bound(fit))


def identifiability_physical(fits_by_group):
    """`identifiability` under the rule of v17 E3 (`fit_unidentifiable`): an arm cannot be identified in a group when at
    least half of its fits fail or leave a physical parameter at a bound. Same keys, plus the rule's name."""
    out = {}
    for group, fits in fits_by_group.items():
        bad = [fit_unidentifiable(f) for f in fits]
        fraction = float(np.mean(bad)) if bad else 1.0
        out[group] = {"bad_fraction": fraction, "identifiable": fraction < 0.5, "tolerance": BOUND_RELATIVE_TOLERANCE,
                      "c_m_absolute_tolerance": C_M_ABSOLUTE_TOLERANCE, "rule": "physical",
                      "at_bound": [physical_at_bound(f) if "parameters" in f and "bounds" in f else None for f in fits]}
    return out


def dispersion(fits_by_group):
    """Coefficient of variation across the fits of the identified time constant and of each conductance
    share, per group."""
    from pi5rc.forecast import make_parameters
    from pi5rc.loss_prior import SHARE_NAMES

    out = {}
    for group, fits in fits_by_group.items():
        params = [make_parameters(f["theta"]) for f in fits if "theta" in f]
        if len(params) < 2:
            out[group] = None
            continue
        tau = np.array([time_constant(p) for p in params])
        shares = np.array([conductance_shares(p) for p in params])
        out[group] = {
            "tau_cv": float(tau.std(ddof=1) / tau.mean()),
            "share_cv": {n: float(shares[:, i].std(ddof=1) / shares[:, i].mean()) for i, n in enumerate(SHARE_NAMES)},
        }
    return out


def cv_ratio_interval(fits_without, fits_with, *, repetitions=500, seed=0):
    """Ratio (without the prior over with the prior) of the coefficient of variation of tau, with a paired
    bootstrap interval over the fits (draws). The protocol words this 'over the origins'; the quantity is a
    dispersion across fits, so the resampling unit is the fit, which the findings report states."""
    from pi5rc.forecast import make_parameters

    def taus(fits):
        return np.array([time_constant(make_parameters(f["theta"])) for f in fits])

    a, b = taus(fits_without), taus(fits_with)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    rng = np.random.default_rng(seed)

    def cv(x):
        """Coefficient of variation, or None when the values are equal up to round-off."""
        if x.size < 2 or x.std(ddof=1) <= 1e-9 * abs(x.mean()):
            return None
        return x.std(ddof=1) / x.mean()

    ratios = []
    for _ in range(repetitions):
        idx = rng.integers(0, n, size=n)
        ca, cb = cv(a[idx]), cv(b[idx])
        if ca is not None and cb is not None:
            ratios.append(ca / cb)
    ca, cb = cv(a), cv(b)
    point = ca / cb if ca is not None and cb is not None else None
    interval = [float(x) for x in np.quantile(ratios, [0.025, 0.975])] if ratios else None
    return {"ratio": None if point is None else float(point), "interval": interval}


__all__ = ["acf_interval", "cv_ratio_interval", "dispersion", "fit_unidentifiable", "free_head_predictions", "hourly_acf", "identifiability",
           "identifiability_physical", "moving_block_interval", "physical_at_bound"]
