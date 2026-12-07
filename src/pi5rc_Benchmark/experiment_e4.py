"""Experiment E4 of protocol v09 (v08 text below, extended: tau is read, both schedules are probed, E4.eta): falsification of the schedule (the proposal's H3), groups A and C only.

H4a: re-identification with the scheduled edges moved by -30 and +30 minutes moves the retention factors
rho_c and rho_f and the mass capacitance C_m by less than 5 per cent of the nominal value. H4b: the hourly
residual of the nominal fit has no structure aligned with o_k (its autocorrelation interval at 24 h and at
the first harmonic, 12 h, contains zero). H4c: the median consumption in the hours with o_k = 0 is at most
10 per cent of the median in the weekday class hours. PC4: the same identification with the schedule
shifted by 6 hours must move at least one read quantity beyond the tolerance in at least one scheduled
group. The corrector plays no part; every number comes from the training and validation blocks.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .fit_cache import cached_fit_group as fit_group
from pi5rc.occupancy import _in_ranges
from pi5rc.forecast import forecast_origins, group_model, make_parameters
from pi5rc.damping import dampings
from pi5rc.schedule_perturbation import shift_schedule

from .diagnostics import acf_interval, hourly_acf
from . import band_metric
from .draws_exec import map_draws
from .experiment_e6 import VALIDATION_WELCH, select_eta
from .experiments import REGIMES, REPETITIONS, SEEDS, declared_inputs, draw_seeds, measured_windows
from .splits import origin_indices
from .stats import nrmse
from .windows import range_interval, sub_windows

TOLERANCE = 5.0  # per cent of the nominal value, declared before the first run
OFF_RATIO_LIMIT = 0.10
SHIFT_MINUTES = (-30, 30)
CONTROL_MINUTES = 360  # the wrong-schedule positive control, 6 hours
QUANTITIES = ("tau", "rho_c", "rho_f", "c_m")
# v17 E4.a (line 404): tau, rho_c and rho_f, the conditioned and the floating damping, and C_m. Passed by the campus runner.
V17_QUANTITIES = ("tau", "rho_c", "rho_f", "k_c", "k_f", "c_m")
ETA_QUANTITIES = ("tau", "rho_c")  # read in the exploratory contrast E4.eta
LAGS = {"period": 24, "first_harmonic": 12}
KNOWN_DISCREPANCY = ("2024-10-01", "2024-10-27")  # weeks before the first term, reported apart
ALPHA = 0.05


def read_quantities(theta):
    """tau, rho_c, rho_f of Eq. (8) (exp(-K dt / C_m) with dt = 1 h), the conditioned and the floating damping K_c and
    K_f, and C_m, from the seven physical values."""
    p = make_parameters(theta)
    kc, kf = dampings(p)
    return {"tau": float(p.c_m / kc), "rho_c": float(np.exp(-kc / p.c_m)), "rho_f": float(np.exp(-kf / p.c_m)), "c_m": float(p.c_m),
            "k_c": float(kc), "k_f": float(kf)}


def movement(nominal, perturbed, quantities=QUANTITIES):
    """Percentage movement of each read quantity relative to the nominal value."""
    return {q: 100.0 * (perturbed[q] - nominal[q]) / nominal[q] for q in quantities}


def mean_interval(values, *, level, repetitions, seed):
    """Percentile bootstrap interval of the mean over fit draws at confidence `level`."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, v.size, v.size)].mean() for _ in range(repetitions)]
    tail = 100.0 * (1.0 - level) / 2.0
    return [float(x) for x in np.percentile(means, [tail, 100.0 - tail])]


def median_ratio(energy, occupancy, mask):
    """Median consumption in the o_k = 0 hours of `mask` over the median in the weekday class hours
    (o_k = 1, whole training and validation block). NaN when either set is empty."""
    off, on = energy[(occupancy == 0) & mask], energy[occupancy == 1]
    if off.size == 0 or on.size == 0 or np.median(on) <= 0:
        return float("nan")
    return float(np.median(off) / np.median(on))


def ratio_interval(energy, occupancy, mask, days, *, repetitions, seed):
    """Bootstrap interval of the median ratio, resampling whole days."""
    unique = np.unique(days)
    rng = np.random.default_rng(seed)
    index = {d: np.flatnonzero(days == d) for d in unique}
    values = []
    for _ in range(repetitions):
        pick = np.concatenate([index[d] for d in unique[rng.integers(0, unique.size, unique.size)]])
        r = median_ratio(energy[pick], occupancy[pick], mask[pick])
        if np.isfinite(r):
            values.append(r)
    if not values:
        return None
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def off_schedule_rows(group, energy, occupancy, days, calendar, *, repetitions, seed):
    """H4c rows. Group A: one row. Group C: term days and non-term days apart; the weeks before the first
    term are reported apart and are not part of the verdict."""
    everything = np.ones(energy.shape, dtype=bool)
    discrepancy = (days >= np.datetime64(KNOWN_DISCREPANCY[0], "D")) & (days <= np.datetime64(KNOWN_DISCREPANCY[1], "D"))
    if group == "A":
        masks = {"all": everything}
    else:
        term = _in_ranges(days, calendar["terms"]) & ~_in_ranges(days, calendar["excluded_periods"])
        masks = {"term_days": term & ~discrepancy, "non_term_days": ~term & ~discrepancy}
    rows = {}
    for name, mask in masks.items():
        if not mask.any():  # a category with no day in the window (for example no non-term days) is not applicable
            continue
        rows[name] = {"ratio": median_ratio(energy, occupancy, mask),
                      "interval": ratio_interval(energy, occupancy, mask, days, repetitions=repetitions, seed=seed),
                      "in_verdict": True}
    if group == "C" and discrepancy.any():
        rows["before_first_term"] = {"ratio": median_ratio(energy, occupancy, discrepancy),
                                     "interval": ratio_interval(energy, occupancy, discrepancy, days, repetitions=repetitions, seed=seed),
                                     "in_verdict": False}
    for row in rows.values():
        row["holds"] = bool(np.isfinite(row["ratio"]) and row["ratio"] <= OFF_RATIO_LIMIT)
    return rows


def verdict(h4a, h4b, h4c, pc4, converged, invalidation_not_supported=False):
    """Protocol v08 rule for the proposal's H3: inconclusive when the perturbed arm did not converge or PC4
    does not detect the shifted schedule; supported when H4a, H4b and H4c all hold; partially supported
    when some hold; not supported when none holds.

    `invalidation_not_supported` (v17 line 408, the campus runner): not supported as soon as a read quantity moves
    beyond tolerance (H4a fails) or the residual shows structure (H4b fails), which invalidates the physical reading;
    partially supported is then left to H4c failing alone."""
    if not converged or not pc4:
        return "inconclusive"
    if invalidation_not_supported and not (h4a and h4b):
        return "not supported"
    holds = [bool(h4a), bool(h4b), bool(h4c)]
    return "supported" if all(holds) else "partially supported" if any(holds) else "not supported"


def _fit(campaign, group, occupancy, auxiliary, seed, fit_kwargs):
    return fit_group(campaign.groups[group], campaign.outdoor, occupancy, campaign.blocks,
                     auxiliary=auxiliary, seed=seed, **fit_kwargs)


def _select_eta(campaign, g, occ, aux, seed, fit_kwargs, nominal, val_idx):
    """The eta of (Exp. E6) for one group and draw, selected on the validation block from the fits at the
    nominal schedule; returns (eta, the fit at that eta). eta = 0.0 means the term is not kept."""
    fits = {0.0: nominal}
    for eta in band_metric.ETA_GRID:
        fits[eta] = fit_group(campaign.groups[g], campaign.outdoor, occ, campaign.blocks, auxiliary=aux, seed=seed, eta=eta, **fit_kwargs)
    val_block = campaign.blocks["validation"]
    val_series = np.asarray(campaign.groups[g], float)[val_block]
    val_meas = measured_windows(campaign.groups[g], val_idx)

    def predicted(f):
        return forecast_origins(f["theta"], f["psi"], campaign.outdoor, occ, val_idx, auxiliary=aux)

    val = {e: nrmse(predicted(f), val_meas) for e, f in fits.items()}
    band = {e: band_metric.band_error(predicted(f).reshape(-1), val_series, **VALIDATION_WELCH)["summary"] for e, f in fits.items()}
    eta, _reason = select_eta(val, band)
    return eta, fits[eta]


def _e4_draw(ctx, draw):
    """One draw of E4 for the scheduled groups: the nominal fit, the shifted fits and, for the primary
    schedule, the eta contrast. Returns per group the events the driver accumulates, in the order the
    serial loop would have produced them. Module level so a spawned worker can run it."""
    campaign, inputs, fit_kwargs, eta_contrast = ctx["campaign"], ctx["inputs"], ctx["fit_kwargs"], ctx["eta_contrast"]
    seed, out = draw["effective_seed"], {}
    if draw.get("window", "full") != "full":  # re-identification on a training sub-window (odd/tasks/physics-once.md, S4)
        campaign = replace(campaign, blocks={**campaign.blocks, "train": sub_windows(campaign.blocks["train"])[draw["window"]]})
    for g in ctx["scheduled"]:
        rec = out[g] = {"failed": 0, "nominal_energy": None, "selected": None, "moves": [], "eta": []}
        base_occ, aux = inputs["occupancy"][g], inputs["auxiliary"][g]
        nominal = _fit(campaign, g, base_occ, aux, seed, fit_kwargs)
        if "theta" not in nominal:
            rec["failed"] += 1
            continue
        rec["nominal_energy"] = group_model(nominal["theta"], nominal["psi"], campaign.outdoor, base_occ, auxiliary=aux)["energy"]
        q0 = read_quantities(nominal["theta"])
        if eta_contrast:
            eta_star, eta_nominal = _select_eta(campaign, g, base_occ, aux, seed, fit_kwargs, nominal, ctx["val_idx"])
            rec["selected"] = eta_star if eta_star > 0 else None
            q0_eta = read_quantities(eta_nominal["theta"])
        for m in ctx["shifts"]:
            shifted = _fit(campaign, g, shift_schedule(base_occ, m), aux, seed, fit_kwargs)
            if "theta" not in shifted:
                rec["failed"] += 1
                continue
            mv = movement(q0, read_quantities(shifted["theta"]), ctx.get("quantities", QUANTITIES))
            rec["moves"].append((m, mv))
            if eta_contrast and m in SHIFT_MINUTES:
                if eta_star > 0:
                    eta_shifted = fit_group(campaign.groups[g], campaign.outdoor, shift_schedule(base_occ, m), campaign.blocks,
                                            auxiliary=aux, seed=seed, eta=eta_star, **fit_kwargs)
                    mv_eta = movement(q0_eta, read_quantities(eta_shifted["theta"])) if "theta" in eta_shifted else None
                else:
                    mv_eta = mv  # the criterion selected eta = 0: the two arms coincide
                if mv_eta is not None:
                    rec["eta"].append((m, mv_eta, mv))
    return out


def run_e4(campaign, calendar, *, schedule="alternative", also_nominal=True, **kwargs):
    """Both schedules are probed (v09): the record of `schedule` (the primary alternative by default, with
    the exploratory contrast E4.eta) and, under 'nominal_schedule', the same experiment on the nominal
    calendar schedule. `quantities` (default QUANTITIES; the campus runner passes V17_QUANTITIES) and
    `invalidation_not_supported` (see `verdict`) reach both schedules."""
    record = run_e4_schedule(campaign, calendar, schedule=schedule, eta_contrast=True, **kwargs)
    if also_nominal and schedule != "nominal":
        record["nominal_schedule"] = run_e4_schedule(campaign, calendar, schedule="nominal", eta_contrast=False, **kwargs)
    return record


def run_e4_schedule(campaign, calendar, *, schedule="alternative", workers=1, eta_contrast=False, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, bootstrap_repetitions=2000,
                    quantities=QUANTITIES, invalidation_not_supported=False):
    quantities = tuple(quantities)
    if not quantities or any(q not in V17_QUANTITIES for q in quantities):
        raise ValueError(f"quantities must be read quantities among {V17_QUANTITIES}")
    if not set(ETA_QUANTITIES) <= set(quantities):
        raise ValueError(f"quantities must hold the quantities of E4.eta {ETA_QUANTITIES}")
    fit_kwargs = dict(fit_kwargs or {})
    inputs = declared_inputs(campaign, calendar, schedule)
    scheduled = REGIMES["scheduled"]
    # The physics fit is deterministic across draws (odd/tasks/physics-once.md): instead of draws, the experiment is
    # evaluated on the full training block and on three training sub-windows; the intervals are ranges over them.
    first_draw = draw_seeds(seeds, repetitions)[0]
    draws = [{**first_draw, "window": name} for name in ("full", *sub_windows(campaign.blocks["train"]))]
    train_val = slice(campaign.blocks["train"].start, campaign.blocks["validation"].stop)
    days = np.asarray(campaign.timestamps).astype("datetime64[D]")[train_val]
    shifts = (*SHIFT_MINUTES, CONTROL_MINUTES)
    moves = {g: {m: {q: [] for q in quantities} for m in shifts} for g in scheduled}
    nominal_energy = {g: [] for g in scheduled}
    eta_moves = {g: {m: {q: [] for q in ETA_QUANTITIES} for m in SHIFT_MINUTES} for g in scheduled}
    zero_moves = {g: {m: {q: [] for q in ETA_QUANTITIES} for m in SHIFT_MINUTES} for g in scheduled}
    selected_eta = {g: [] for g in scheduled}
    val_idx = origin_indices(campaign.splits, campaign.timestamps, "validation")
    failed = 0
    full_value = {}  # the value of the fit on the full training block, never another window's
    ctx = {"campaign": campaign, "inputs": inputs, "scheduled": scheduled, "shifts": shifts, "val_idx": val_idx,
           "fit_kwargs": fit_kwargs, "eta_contrast": eta_contrast}
    if quantities != QUANTITIES:  # only when asked, so the context (and its checkpoint digest) of the other runs is unchanged
        ctx["quantities"] = quantities
    for window, out in zip(draws, map_draws(_e4_draw, ctx, draws, workers)):
        for g, rec in out.items():
            failed += rec["failed"]
            if rec["nominal_energy"] is None:
                continue
            if window["window"] == "full":  # the residual structure (E4.b) is read on the full-training fit
                nominal_energy[g].append(rec["nominal_energy"])
            if eta_contrast:
                selected_eta[g].append(rec["selected"])
            is_full = window["window"] == "full"
            for m, mv in rec["moves"]:
                for q, v in mv.items():
                    moves[g][m][q].append(v)
                    if is_full:
                        full_value[("move", g, m, q)] = v
            for m, mv_eta, mv in rec["eta"]:
                for q in ETA_QUANTITIES:
                    eta_moves[g][m][q].append(mv_eta[q])
                    zero_moves[g][m][q].append(mv[q])
                    if is_full:
                        full_value[("eta", g, m, q)], full_value[("zero", g, m, q)] = mv_eta[q], mv[q]
    converged = failed == 0
    m_tests = len(scheduled) * len(quantities) * len(SHIFT_MINUTES)
    level = 1.0 - ALPHA / m_tests  # Holm's first step; the criterion is interval containment, not a p-value
    h4a_rows, h4a_holds = {}, {}
    for g in scheduled:
        h4a_rows[g], ok = {}, True
        for m in SHIFT_MINUTES:
            for q in quantities:
                v = moves[g][m][q]
                interval = range_interval(v)
                inside = bool(interval is not None and -TOLERANCE < interval[0] and interval[1] < TOLERANCE)
                h4a_rows[g][f"{q}@{m:+d}min"] = {"mean_movement_pct": full_value.get(("move", g, m, q)), "interval": interval, "within_tolerance": inside}
                ok &= inside
        h4a_holds[g] = ok
    control_rows = {g: {q: full_value.get(("move", g, CONTROL_MINUTES, q)) for q in quantities} for g in scheduled}
    pc4 = any(abs(v) > TOLERANCE for g in scheduled for v in control_rows[g].values() if v is not None)
    h4b_rows, h4b_holds, h4c_rows, h4c_holds = {}, {}, {}, {}
    for g in scheduled:
        energy = np.asarray(campaign.groups[g])[train_val]
        if nominal_energy[g]:
            residual = energy - np.mean(nominal_energy[g], axis=0)[train_val]
            rows = {}
            for name, lag in LAGS.items():
                lo, hi = acf_interval(residual, lag, repetitions=bootstrap_repetitions, seed=13)
                rows[name] = {"lag_hours": lag, "acf": hourly_acf(residual, lag), "interval": [lo, hi], "contains_zero": bool(lo <= 0 <= hi)}
            h4b_rows[g] = rows
            h4b_holds[g] = all(r["contains_zero"] for r in rows.values())
        else:
            h4b_rows[g], h4b_holds[g] = None, False
        occ = inputs["occupancy"][g][train_val]
        h4c_rows[g] = off_schedule_rows(g, energy, occ, days, calendar, repetitions=bootstrap_repetitions, seed=17)
        h4c_holds[g] = all(r["holds"] for r in h4c_rows[g].values() if r["in_verdict"])
    h4a, h4b, h4c = (all(h.values()) for h in (h4a_holds, h4b_holds, h4c_holds))
    e4_eta = None
    if eta_contrast:
        e4_eta = {"selected_eta": selected_eta, "groups": {}, "note": "exploratory, outside the confirmatory family, no verdict"}
        for g in scheduled:
            e4_eta["groups"][g] = {}
            for m in SHIFT_MINUTES:
                for q in ETA_QUANTITIES:
                    a, b = np.asarray(eta_moves[g][m][q], float), np.asarray(zero_moves[g][m][q], float)
                    if not a.size:
                        continue
                    e4_eta["groups"][g][f"{q}@{m:+d}min"] = {
                        "eta_arm_movement_pct": full_value.get(("eta", g, m, q)), "zero_arm_movement_pct": full_value.get(("zero", g, m, q)),
                        "difference_interval": range_interval(a - b),
                    }
    reading_extra = {}
    if quantities != QUANTITIES or invalidation_not_supported:
        reading_extra = {"quantities": list(quantities), "invalidation_not_supported": bool(invalidation_not_supported)}
    return {
        **reading_extra,
        "schedule": schedule, "E4eta": e4_eta,
        "draws": draws, "interval_kind": "range over the full training block and three training sub-windows (not a confidence interval)", "tolerance_pct": TOLERANCE, "off_ratio_limit": OFF_RATIO_LIMIT, "failed_fits": failed,
        "H4a": {"rows": h4a_rows, "holds_by_group": h4a_holds, "holds": h4a, "interval_level": level},
        "H4b": {"rows": h4b_rows, "holds_by_group": h4b_holds, "holds": h4b},
        "H4c": {"rows": h4c_rows, "holds_by_group": h4c_holds, "holds": h4c},
        "PC4": {"mean_movement_pct": control_rows, "detects": bool(pc4), "shift_minutes": CONTROL_MINUTES},
        "physical_reading_invalidated": bool(not h4a or not h4b),
        "verdict": verdict(h4a, h4b, h4c, pc4, converged, invalidation_not_supported),
    }
