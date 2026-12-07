"""Identification of one group on measured data (r15 Ec. 17 to 20, protocol v08).

Fits the seven physical parameters and the four emitter coefficients of one group by bounded
least squares on the training block, minimising

    L_data + lambda L_phys + eta L_spec + mu L_prior

written as a vector of residuals. Groups share no fitted parameter and every term is a sum over
groups, so the groups are fitted one at a time. The prior weight mu is chosen per fit from a declared
grid by the data loss on the VALIDATION block; the test block never enters.

Implementation decisions the documents leave open (declared here, flagged in the findings report):
the data term is evaluated on the energy divided by the mean training energy of the group (a constant
per-group factor, equivalent to rescaling lambda, eta and mu by that factor); lambda = 1 as in the
synthetic configuration of protocol v05; the start rule and the bounds below; the three starts are a
low-gain start, a high-gain start and a log-normal perturbation (spread 0.3) of the first.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss", "Spectral electrical term"],
    "equations": ["16", "17", "18", "19", "20", "21", "22", "23"],
    "invariants": ["start_rule", "fit_recovers_prediction", "fit_selects_mu_on_validation"],
}

import time

import numpy as np
from scipy.optimize import least_squares

from .cop import COP_0
from .damping import dampings
from .emitter import initial_emitter
from .forecast import group_model, make_parameters
from .loss_prior import PRIOR_V08, SHARE_NAMES
from .loss_spectral import BINS, LENGTH, band_energies
from .schedule import T_OCC

LAMBDA = 1.0
MU_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BOUND_FACTORS = (0.01, 100.0)
START_SIGMA = 0.3
KAPPA_FRACTION = 0.25  # start gain intensity as a fraction of the mean conditioned load
KAPPA_HIGH_FRACTION = 2.0  # the second, high-gain start
BOUND_RELATIVE_TOLERANCE = 0.01  # v08, E3: a parameter within 1 per cent of a bound is at it
MIN_USABLE_HOURS = 24  # a fit with a `valid` array needs at least one day of usable hours in the training and in the validation block
PARAMETER_ORDER = ("h_em", "h_ms", "h_is", "h_w", "h_ve", "c_m", "kappa", "a", "b", "c", "d")


def _check_valid(valid, n, what="series"):
    """`valid` as a boolean array of the length of the series (True = usable), or ValueError."""
    valid = np.asarray(valid)
    if valid.ndim != 1 or valid.size != n:
        raise ValueError(f"valid must be a one-dimensional array with one entry per hour of the {what} ({n}), got shape {valid.shape}")
    return valid.astype(bool)


def _fill(values, valid):
    """`values` with a finite placeholder in every non-finite masked hour: the linear interpolation over the usable hours
    (the physics state runs through the hour, so the placeholder is the smoothest neighbour, never zero). Returns the same
    object when nothing needs filling; the caller's array is never written."""
    values = np.asarray(values, dtype=float)
    bad = ~np.isfinite(values)
    if not bad.any():
        return values
    if (bad & valid).any():
        raise ValueError("a usable hour (valid True) has a non-finite value: only masked hours may hold NaN")
    anchors = np.flatnonzero(valid)
    out = values.copy()
    out[bad] = np.interp(np.flatnonzero(bad), anchors, values[anchors])
    return out


def _clean(energy, outdoor, setpoint, valid):
    """The load, outdoor temperature and (array) setpoint with finite placeholders in the masked hours, for the
    computation only. Raises when a usable hour is non-finite. Energy placeholders never matter (weight 0)."""
    energy = np.asarray(energy, dtype=float)
    if not np.isfinite(energy[valid]).all():
        raise ValueError("a usable hour (valid True) has a non-finite load: only masked hours may hold NaN")
    energy = np.where(valid, energy, 0.0) if not np.isfinite(energy).all() else energy
    outdoor = _fill(outdoor, valid)
    if setpoint is not None and np.ndim(setpoint) > 0:
        setpoint = _fill(setpoint, valid)
    return energy, outdoor, setpoint


def _require_usable(valid, section, name, minimum=MIN_USABLE_HOURS):
    count = int(valid[section].sum())
    if count < minimum:
        raise ValueError(f"valid leaves {count} usable hours in the {name} block, fewer than the {minimum} a fit needs")
    return count


def start_values(energy, outdoor, occupancy, *, auxiliary, cop0=COP_0, prior=PRIOR_V08, mode="abs", setpoint=None, valid=None):
    """First point of a fit, from the TRAINING block only.

    The sum of the conductances is the mean conditioned load (mean training energy minus the
    auxiliary consumption, times COP_0) divided by the mean difference between the outdoor
    temperature and the setpoint in the conditioned hours; the shares start at the prior centres
    (normalised), the time constant at its centre, and kappa at a fraction of the mean load.
    In 'abs' (default) the difference is mean(outdoor) - T_OCC, clipped to at least 1 (cooling-only, as always);
    in 'heating' and 'cooling' it is |mean(outdoor) - mean(setpoint)| in the conditioned hours, clipped to at
    least 1, with `setpoint` a scalar or a per-hour array aligned with the series (default T_OCC).
    With `valid` (boolean per hour, True = usable; None = today) only the usable conditioned hours are read, and the
    masked hours may hold NaN.
    """
    energy, outdoor = np.asarray(energy, float), np.asarray(outdoor, float)
    on = np.asarray(occupancy).astype(bool)
    if valid is not None:
        valid = _check_valid(valid, energy.size)
        on = on & valid
        if not on.any():
            raise ValueError("valid leaves no usable conditioned hours in the training block")
    if not on.any():
        raise ValueError("The group has no conditioned hours in the training block")
    load = max(float(energy[on].mean()) - auxiliary, 1e-6) * cop0
    if mode == "abs":
        delta = max(float(outdoor[on].mean()) - T_OCC, 1.0)
    elif mode in ("heating", "cooling"):
        sp = T_OCC if setpoint is None else np.asarray(setpoint, float)
        sp = float(sp) if np.ndim(sp) == 0 else float(sp[on].mean())
        delta = max(abs(float(outdoor[on].mean()) - sp), 1.0)
    else:
        raise ValueError("mode must be one of ('abs', 'heating', 'cooling')")
    centres = {n: c for n, (c, _) in prior["shares"].items()}
    total = sum(centres[n] for n in SHARE_NAMES)
    h_sum = load / delta
    h = {n: h_sum * centres[n] / total for n in SHARE_NAMES}
    probe = make_parameters([h["h_em"], h["h_ms"], h["h_is"], h["h_w"], h["h_ve"], 1.0, 0.0])
    kc, _ = dampings(probe)
    c_m = prior["tau"][0] * kc
    return np.array(
        [h["h_em"], h["h_ms"], h["h_is"], h["h_w"], h["h_ve"], c_m, KAPPA_FRACTION * load]
    )


def bounds_for(theta0, psi0, a_max=None):
    """Bounds of a fit: 0.01 to 100 times the start for the five conductances and C_m, kappa from 0
    to 100 times its start, and the emitter coefficients as in the synthetic configuration.

    `a_max` (None everywhere but the toy gate's aggregate arm of E3.c, S14) lowers the upper bound of the emitter
    retention `a` from just below 1 to `a_max`; None leaves every bound as it was."""
    lo_f, hi_f = BOUND_FACTORS
    lo = list(theta0[:6] * lo_f) + [0.0, np.nextafter(0.0, 1.0), 0.0, -5.0, -20.0]
    hi = list(theta0[:6] * hi_f) + [100 * theta0[6]] + [np.nextafter(1.0, 0.0), max(1.0, 2 * psi0[1]), 5.0, 20.0]
    if a_max is not None:
        if not 0.0 < a_max < 1.0:
            raise ValueError("a_max must lie in (0, 1)")
        hi[7] = min(hi[7], float(a_max))
    return np.array(lo), np.array(hi)


def _prior_residuals(theta, prior):
    p = make_parameters(theta)
    kc, _ = dampings(p)
    tau = p.c_m / kc
    values = np.array([getattr(p, n) for n in SHARE_NAMES])
    shares = values / values.sum()
    out = [(np.log(tau) - np.log(prior["tau"][0])) / prior["tau"][1]]
    for n, s in zip(SHARE_NAMES, shares):
        centre, sigma = prior["shares"][n]
        out.append((np.log(s) - np.log(centre)) / sigma)
    return np.array(out)


def _parts(x, *, outdoor, occupancy, energy, section, mean_energy, mu, eta, lam, auxiliary,
           n_groups, prior, single_damping=False, eps=1e-6, cop0=COP_0, mode="abs", setpoint=None, valid=None):
    """The residual vector of Eq. (17) split by term: data, physics, prior (mu > 0) and spectral (eta > 0).

    With `valid` (boolean per hour of the arrays, True = usable; None = today) the data and physics residuals are
    multiplied by the 0/1 weights and normalised by the usable count of the section, so a masked hour contributes
    nothing, no row is deleted and the physics state still runs through it; masked hours may hold NaN."""
    theta, psi = x[:7], x[7:]
    weight = None
    if valid is not None:
        valid = _check_valid(valid, np.asarray(energy).size)
        if eta > 0 and not valid[section].all():
            raise ValueError("the spectral term is not defined over a masked block (valid has False hours in the section)")
        energy, outdoor, setpoint = _clean(energy, outdoor, setpoint, valid)
        weight = valid[section].astype(float)
    model = group_model(theta, psi, outdoor, occupancy, auxiliary=auxiliary, single_damping=single_damping,
                        cop0=cop0, mode=mode, setpoint=setpoint)
    count = section.stop - section.start if valid is None else int(valid[section].sum())
    if count == 0:
        raise ValueError("valid leaves no usable hour in the section")
    scale = mean_energy * np.sqrt(count)
    parts = {
        "data": (model["energy"][section] - energy[section]) / scale,
        "physics": np.sqrt(lam) * model["residual"][section] / np.sqrt(count),
    }
    if weight is not None:
        parts = {k: v * weight for k, v in parts.items()}
    if mu > 0:
        parts["prior"] = np.sqrt(mu) * _prior_residuals(theta, prior)
    if eta > 0:
        block = slice(section.start, section.stop)
        bp = band_energies(model["energy"][block])
        bm = band_energies(energy[block])
        parts["spectral"] = np.sqrt(eta / (len(BINS) * n_groups)) * np.log((bp + eps) / (bm + eps))
    return parts


def _residuals(x, **kwargs):
    return np.concatenate(list(_parts(x, **kwargs).values()))


def term_values(x, **kwargs):
    """Each term's contribution to the minimised sum of squares at x; absent terms are zero."""
    parts = _parts(x, **kwargs)
    return {name: float(np.sum(parts[name] ** 2)) if name in parts else 0.0 for name in ("data", "physics", "prior", "spectral")}


def validation_data_loss(x, outdoor, occupancy, energy, blocks, mean_energy, auxiliary, single_damping=False,
                         cop0=COP_0, mode="abs", setpoint=None, valid=None):
    """Eq. (18) on the validation block, on the energy scaled by the group's training mean. With `valid` the mean is
    over the usable validation hours (masked hours may hold NaN)."""
    if valid is not None:
        valid = _check_valid(valid, np.asarray(energy).size)
        _require_usable(valid, blocks["validation"], "validation", 1)
        energy, outdoor, setpoint = _clean(energy, outdoor, setpoint, valid)
    model = group_model(x[:7], x[7:], outdoor, occupancy, auxiliary=auxiliary, single_damping=single_damping,
                        cop0=cop0, mode=mode, setpoint=setpoint)
    v = blocks["validation"]
    err = ((model["energy"][v] - energy[v]) / mean_energy) ** 2
    return float(np.mean(err if valid is None else err[valid[v]]))


def fit_group(
    energy, outdoor, occupancy, blocks, *, auxiliary, seed, mu_grid=MU_GRID, eta=0.0,
    lam=LAMBDA, n_groups=4, prior=PRIOR_V08, max_nfev=2000, single_damping=False, a_max=None,
    cop0=COP_0, mode="abs", setpoint=None, valid=None,
):
    """One fit of one group. `energy`, `outdoor`, `occupancy` are the whole hourly series; only the
    training block drives the fit and only the validation block selects among starts and weights.
    `a_max` (default None: no change) caps the emitter retention `a`; a start above it is moved onto the cap.
    `mode` ('abs' default, 'heating', 'cooling'), `setpoint` (scalar or per-hour array; default T_OCC) and `cop0`
    (default COP_0) select the physics of the group; the defaults are the behaviour before they existed.
    `valid` (default None = today): boolean per-hour array of the whole series, True = usable. Hours with valid False carry
    weight 0 in the data and physics terms (normalised by the usable count), the energy scale and the start read the usable
    hours only, the physics state runs through them, and they may hold NaN in the load, the outdoor temperature and the
    setpoint (never in a usable hour: ValueError). The training and the validation block need at least MIN_USABLE_HOURS
    usable hours each; the spectral term (eta > 0) is refused over a masked training block. The caller's arrays are never
    modified; the result then also reports `usable_hours` per block."""
    started = time.perf_counter()
    train, val = blocks["train"], blocks["validation"]
    end = val.stop
    n_series = np.asarray(energy).size
    outdoor, energy, occupancy = (np.asarray(a)[:end] for a in (outdoor, energy, occupancy))
    if setpoint is not None and np.ndim(setpoint) > 0:
        setpoint = np.asarray(setpoint, float)[:end]
    if valid is not None:
        valid = _check_valid(valid, n_series)[:end]
        usable_hours = {"train": _require_usable(valid, train, "training"), "validation": _require_usable(valid, val, "validation")}
        if eta > 0 and not valid[train].all():
            raise ValueError("the spectral term is not defined over a masked block (valid has False hours in the training block)")
        energy, outdoor, setpoint = _clean(energy, outdoor, setpoint, valid)  # placeholders live only inside this call
    theta0 = start_values(
        energy[train], outdoor[train], occupancy[train], auxiliary=auxiliary, prior=prior, cop0=cop0, mode=mode,
        setpoint=setpoint[train] if np.ndim(setpoint) > 0 else setpoint,
        valid=None if valid is None else valid[train],
    )
    psi0 = initial_emitter(make_parameters(theta0))
    lo, hi = bounds_for(theta0, psi0, a_max)
    if a_max is not None:  # a start must lie inside the bounds
        psi0 = np.array([min(psi0[0], a_max), *psi0[1:]])
    rng = np.random.default_rng(seed)
    base = np.r_[theta0, psi0]
    # Three starts, chosen for diversity and judged by the validation loss: the low-gain start, a
    # high-gain start (the gain intensity is the parameter along which the loss is multimodal) and one
    # seeded log-normal perturbation of the low-gain start.
    high = base.copy()
    high[6] = min(KAPPA_HIGH_FRACTION * theta0[6] / KAPPA_FRACTION, hi[6] / 1.5)
    jitter = base.copy()
    lower = np.where(lo[:7] > 0, lo[:7] * 1.5, 0.05 * base[:7])  # kappa has a zero bound: keep its start positive
    jitter[:7] = np.clip(base[:7] * np.exp(START_SIGMA * rng.normal(size=7)), lower, hi[:7] / 1.5)
    starts = [base, high, jitter]
    mean_energy = float(energy[train].mean() if valid is None else energy[train][valid[train]].mean())
    common = {
        "outdoor": outdoor[: train.stop],
        "occupancy": occupancy[: train.stop],
        "energy": energy[: train.stop],
        "section": slice(train.start, train.stop),
        "mean_energy": mean_energy,
        "eta": eta,
        "lam": lam,
        "auxiliary": auxiliary,
        "n_groups": n_groups,
        "prior": prior,
        "single_damping": single_damping,
        "cop0": cop0,
        "mode": mode,
        "setpoint": setpoint[: train.stop] if np.ndim(setpoint) > 0 else setpoint,
    }
    if valid is not None:
        common["valid"] = valid[: train.stop]
    outcomes = []
    for mu in mu_grid:
        records, candidates = [], []
        for start in starts:
            try:
                fitted = least_squares(
                    _residuals, start, bounds=(lo, hi), jac="3-point", kwargs={**common, "mu": mu},
                    ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=max_nfev,
                )
                loss = validation_data_loss(fitted.x, outdoor, occupancy, energy, blocks, mean_energy, auxiliary, single_damping,
                                            cop0, mode, setpoint, valid)
                if not np.isfinite(fitted.x).all() or not np.isfinite(loss):
                    raise ValueError("nonfinite fitted vector or validation loss")
                records.append({"success": bool(fitted.success), "nfev": int(fitted.nfev), "validation_loss": loss})
                candidates.append((loss, tuple(fitted.x), fitted))
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                records.append({"success": False, "exception": str(exc)})
        if candidates:
            best = min(candidates, key=lambda c: (c[0], c[1]))
            outcomes.append({"mu": mu, "loss": best[0], "x": np.asarray(best[2].x), "fit": best[2], "starts": records})
        else:
            outcomes.append({"mu": mu, "loss": None, "starts": records})
    usable = [o for o in outcomes if o["loss"] is not None]
    if not usable:
        return {"success": False, "reason": "all starts failed", "mu_grid": list(mu_grid),
                "seconds": time.perf_counter() - started}
    chosen = min(usable, key=lambda o: (o["loss"], -o["mu"]))
    x = chosen["x"]
    near = np.isclose(x, lo, rtol=BOUND_RELATIVE_TOLERANCE, atol=0) | np.isclose(x, hi, rtol=BOUND_RELATIVE_TOLERANCE, atol=0)
    result = {
        "success": bool(chosen["fit"].success),
        "parameters": dict(zip(PARAMETER_ORDER, x.tolist())),
        "theta": x[:7].tolist(),
        "psi": x[7:].tolist(),
        "start": base.tolist(),
        "bounds": [lo.tolist(), hi.tolist()],
        "at_bound": [n for n, flag in zip(PARAMETER_ORDER, near) if flag],
        "selected_mu": chosen["mu"],
        "mu_grid": list(mu_grid),
        "mu_validation_data_loss": [o["loss"] for o in outcomes],
        "starts": chosen["starts"],
        "mean_training_energy": mean_energy,
        "terms": term_values(x, **common, mu=chosen["mu"]),
        "seconds": time.perf_counter() - started,
    }
    if valid is not None:
        result["usable_hours"] = usable_hours
    return result


__all__ = ["BOUND_FACTORS", "LAMBDA", "LENGTH", "MU_GRID", "bounds_for", "fit_group", "start_values"]
