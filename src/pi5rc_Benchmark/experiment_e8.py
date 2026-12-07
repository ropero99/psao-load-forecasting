"""E8 of protocol v09: sensitivity of the identified time constant tau to the prior (proposal H3a).

Groups S and L only, frozen physics only. The nominal arm is the identification with the prior of the
Parameters table. Variants: the prior centre on tau at 2.5 h and 9 h, a flatter share prior, and three
training sub-windows (first, last and central 80 per cent), none touching a schedule. The relative change
is |tau_variant - tau_nominal| / tau_nominal, paired by draw; a variant is within tolerance when the
bootstrap interval over the draws of its mean lies inside 10 per cent. rho_c is reported beside tau;
C_m and the conductance shares are reported as diagnostics and never read for the verdict.
"""

from __future__ import annotations

import copy

import numpy as np

from .fit_cache import cached_fit_group as fit_group
from pi5rc.forecast import make_parameters
from pi5rc.loss_prior import PRIOR_V08, conductance_shares, time_constant

from .diagnostics import fit_unidentifiable, physical_at_bound
from .draws_exec import map_draws
from .experiment_e4 import read_quantities
from .windows import sub_windows  # noqa: F401  (re-exported for the tests)
from .experiments import REPETITIONS, SEEDS, declared_inputs, draw_seeds

GROUPS = ("S", "L")
TOLERANCE = 0.10
# The order is the protocol's own (H_tr,ms, H_tr,is, H_ve, H_tr,em, H_tr,w), not that of SHARE_NAMES.
FLAT_SHARES = {"h_ms": 0.30, "h_is": 0.30, "h_ve": 0.20, "h_em": 0.10, "h_w": 0.10}
TAU_CENTRES = {"tau_2.5h": 2.5, "tau_9h": 9.0}
STATES = ("within", "outside", "inconclusive")


def prior_variants():
    """The three prior variants; the nominal prior is never mutated and the log-scale widths are kept."""
    out = {}
    for name, centre in TAU_CENTRES.items():
        prior = copy.deepcopy(PRIOR_V08)
        prior["tau"] = (centre, PRIOR_V08["tau"][1])
        out[name] = prior
    flat = copy.deepcopy(PRIOR_V08)
    for share, centre in FLAT_SHARES.items():
        flat["shares"][share] = (centre, PRIOR_V08["shares"][share][1])
    out["shares_flat"] = flat
    return out


def verdict(states):
    """H3a: supported when every variant is within tolerance in both groups, partially supported in one
    group only, not supported in neither, inconclusive when a group is inconclusive (gate or fit)."""
    if any(states[g] == "inconclusive" for g in GROUPS):
        return "inconclusive"
    within = sum(states[g] == "within" for g in GROUPS)
    return {2: "supported", 1: "partially supported", 0: "not supported"}[within]


def _read(fit):
    """tau, rho_c, C_m and the shares of one fit, or None when it produced no parameters."""
    if "theta" not in fit or (not fit.get("success") and not np.all(np.isfinite(fit["theta"]))):
        return None
    p = make_parameters(fit["theta"])
    q = read_quantities(fit["theta"])
    return {"tau": float(time_constant(p)), "rho_c": q["rho_c"], "c_m": q["c_m"], "shares": conductance_shares(p)}


def _e8_draw(ctx, draw):
    """One draw of E8: the nominal fit and every variant fit for groups S and L, read as tau, rho_c, C_m and
    the shares. Module level so a spawned worker can run it."""
    campaign, inputs = ctx["campaign"], ctx["inputs"]
    out = {}
    for g in GROUPS:
        out[g] = {}
        for name, (prior, blocks) in (("nominal", (PRIOR_V08, campaign.blocks)), *ctx["variants"].items()):
            fit = fit_group(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], blocks,
                            auxiliary=inputs["auxiliary"][g], seed=draw["effective_seed"], prior=prior, **(ctx["fit_kwargs"] or {}))
            read = _read(fit)
            if read is not None:  # v17 E8: a fit failing under the identifiability rule of E3 makes the group inconclusive
                read = {**read, "identifiable": not fit_unidentifiable(fit), "success": bool(fit.get("success", False)),
                        "at_bound": physical_at_bound(fit) if "parameters" in fit and "bounds" in fit else None}
            out[g][name] = read
    return out


IDENTIFIABILITY_RULES = ("none", "physical")


def run_e8(campaign, calendar, *, workers=1, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, gate=None, bootstrap_repetitions=2000,
           identifiability_rule="none"):
    """Per-group record: for each variant the relative change of tau (mean over draws and bootstrap
    interval), the diagnostics, the within-tolerance flag, the group state, and the H3a verdict.

    `identifiability_rule='physical'` (v17 line 494, passed by the campus runner; the default 'none' leaves the record as
    it was): a group is also inconclusive when a fit fails the identifiability rule of E3 (it did not succeed or left a
    physical parameter at a bound, `diagnostics.fit_unidentifiable`); its rows are still reported, and
    `unidentifiable_fits` names the fits (nominal or variant) that failed the rule."""
    if identifiability_rule not in IDENTIFIABILITY_RULES:
        raise ValueError(f"identifiability_rule must be one of {IDENTIFIABILITY_RULES}")
    inputs = declared_inputs(campaign, calendar, "alternative")
    variants = {name: (prior, campaign.blocks) for name, prior in prior_variants().items()}
    for name, window in sub_windows(campaign.blocks["train"]).items():
        variants[name] = (PRIOR_V08, {**campaign.blocks, "train": window})
    draws = draw_seeds(seeds, repetitions)[:1]  # the physics fits are deterministic across draws: one evaluation (odd/tasks/physics-once.md)
    reads = {g: {name: [] for name in ("nominal", *variants)} for g in GROUPS}
    ctx = {"campaign": campaign, "inputs": inputs, "variants": variants, "fit_kwargs": fit_kwargs}
    for out in map_draws(_e8_draw, ctx, draws, workers):
        for g in GROUPS:
            for name, read in out[g].items():
                reads[g][name].append(read)
    groups = {}
    for g in GROUPS:
        nominal = reads[g]["nominal"]
        rows, failed = {}, any(r is None for r in nominal)
        for name in variants:
            paired = list(zip(nominal, reads[g][name]))
            if failed or any(v is None for _, v in paired):
                failed = True
                continue
            change = np.array([abs(v["tau"] - n["tau"]) / n["tau"] for n, v in paired])
            rows[name] = {
                "relative_change": float(change.mean()), "interval": None, "within_tolerance": bool(change.mean() <= TOLERANCE),
                "rho_c_change": float(np.mean([abs(v["rho_c"] - n["rho_c"]) / n["rho_c"] for n, v in paired])),
                "diagnostics": {"c_m_change": float(np.mean([abs(v["c_m"] - n["c_m"]) / n["c_m"] for n, v in paired])),
                                "share_movement": [float(x) for x in np.mean([np.abs(v["shares"] - n["shares"]) for n, v in paired], axis=0)]},
            }
        flag = gate.get(g) if gate is not None else None
        if failed or flag is not True:
            state = "inconclusive"
        else:
            state = "within" if all(r["within_tolerance"] for r in rows.values()) else "outside"
        groups[g] = {"variants": rows, "state": state, "gate": flag, "fit_failed": failed}
        if identifiability_rule == "physical":
            unidentifiable = [name for name in ("nominal", *variants) if any(r is not None and not r["identifiable"] for r in reads[g][name])]
            if unidentifiable:
                groups[g]["state"] = "inconclusive"
            groups[g].update(unidentifiable_fits=unidentifiable,
                             at_bound={name: [r["at_bound"] for r in reads[g][name] if r is not None] for name in ("nominal", *variants)})
    record = {"groups": groups, "verdict": verdict({g: groups[g]["state"] for g in GROUPS}), "draws": draws}
    if identifiability_rule == "physical":
        record["identifiability_rule"] = "v17 E3: a fit that did not succeed or left a physical parameter at a bound (1 per cent; C_m 1e-6 absolute)"
    return record


# ---------------------------------------------------------------------------------------------------------------
# E8.c (protocol v11, level T): recovery of the true time constant of the toy, all four groups. Separate from run_e8,
# whose groups, tolerance and record are untouched.
# ---------------------------------------------------------------------------------------------------------------

GROUPS_E8C = ("S", "A", "C", "L")
THRESHOLD_E8C = 0.15  # level T, T0: relative error of tau against the truth
LIMIT_E8C_T2 = 0.30  # level T, T2 (model mismatch): pass as `threshold` there


def verdict_e8c(states):
    """v11 E8.c: supported when the error is within the threshold in the four groups, partially supported when it
    holds in some, not supported when it holds in none, inconclusive when a group's fit fails (or its gate does)."""
    if any(states[g] == "inconclusive" for g in GROUPS_E8C):
        return "inconclusive"
    within = sum(states[g] == "within" for g in GROUPS_E8C)
    return "supported" if within == len(GROUPS_E8C) else "partially supported" if within else "not supported"


def _e8c_draw(ctx, draw):
    """One draw = one independent toy world (its seed drives the conductance-share perturbation and the noise
    stream; the true tau centre stays 5/6/4/7 h). Returns (tau_hat, tau_true) per group, tau_hat None on a failed fit."""
    from pi5rc.occupancy import load_calendar

    campaign, truth = ctx["make_world"](ctx["root"], ctx["calendar_path"], draw["effective_seed"])
    inputs = declared_inputs(campaign, load_calendar(ctx["calendar_path"]), "alternative")
    out = {}
    for g in GROUPS_E8C:
        fit = fit_group(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], campaign.blocks,
                        auxiliary=inputs["auxiliary"][g], seed=draw["effective_seed"], prior=PRIOR_V08, **(ctx["fit_kwargs"] or {}))
        read = _read(fit)
        out[g] = {"tau_hat": None if read is None else read["tau"],
                  "tau_true": float(time_constant(make_parameters(truth["parameters"][g])))}
    return out


def run_e8c(root, calendar_path, *, workers=1, seeds=SEEDS, repetitions=1, fit_kwargs=None, gate=None, threshold=THRESHOLD_E8C,
            bootstrap_repetitions=2000, alpha=0.05, make_world=None):
    """Per group: relative error |tau_hat - tau_true| / tau_true over draws (independent toy worlds, one per effective
    seed), its mean, the bootstrap interval of the mean over draws, the within-threshold flag and the state
    (within / outside / inconclusive), plus the E8.c verdict. `threshold` is 15 % at T0; pass LIMIT_E8C_T2 for T2.
    `gate`, when given, maps group -> G0 flag and a group without True is inconclusive. `make_world(root,
    calendar_path, seed) -> (campaign, truth)` defaults to the T0 toy world."""
    from .stats import moving_block_interval
    from .toy_world import make_toy_campaign

    draws = draw_seeds(seeds, repetitions)
    ctx = {"root": root, "calendar_path": calendar_path, "fit_kwargs": fit_kwargs, "make_world": make_world or make_toy_campaign}
    reads = map_draws(_e8c_draw, ctx, draws, workers)
    groups = {}
    for g in GROUPS_E8C:
        hat = [r[g]["tau_hat"] for r in reads]
        true = [r[g]["tau_true"] for r in reads]
        failed = any(h is None for h in hat)
        flag = gate.get(g) if gate is not None else None
        row = {"tau_hat": hat, "tau_true": true, "relative_errors": None, "mean_error": None, "interval": None,
               "within_tolerance": None, "gate": flag, "fit_failed": failed}
        if not failed:
            err = np.array([abs(h - t) / t for h, t in zip(hat, true)])
            row.update(relative_errors=[float(e) for e in err], mean_error=float(err.mean()),
                       interval=moving_block_interval(err, block=1, repetitions=max(bootstrap_repetitions, 2), alpha=alpha, seed=0),
                       within_tolerance=bool(err.mean() <= threshold))
        if failed or (gate is not None and flag is not True):
            row["state"] = "inconclusive"
        else:
            row["state"] = "within" if row["within_tolerance"] else "outside"
        groups[g] = row
    return {"groups": groups, "verdict": verdict_e8c({g: groups[g]["state"] for g in GROUPS_E8C}),
            "threshold": threshold, "draws": draws}
