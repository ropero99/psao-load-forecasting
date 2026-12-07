"""E12 of protocol v19: the assimilated forecast against a Kalman grey-box state estimator (proposal r19, H9).

Arm: the assimilated forecast of E10, unchanged (`experiment_e10.unit_arms`, key `assimilated_memory`: calendar,
outdoor temperature at the target hour, thermal memory with tau fitted on the training block, autoregression on the
lags 1, 2, 3, 24 and 168 h plus the previous-24 h mean, run from the load observed before each origin).
Comparator: the Kalman grey-box of (Ec. 32) (`pi5rc.kalman_greybox`): states x1 (thermal memory scaled by its gain)
and x2 (first-order disturbance), the calendar of `assimilation.calendar_design` and the direct input coefficient as
constant states with diffuse variance 1e7; rho, the gain, phi and the three variances by maximum likelihood of the
innovations on the training block (the first p innovations left out, p = number of constant states), L-BFGS-B on
(log tau, atanh phi, log variances) from four starts (the E10 memory tau, 6, 48 and 336 h), the best converged start
kept; no converged start is a fit failure. Forecast: the Kalman prediction, one-step (each target hour from the state
filtered up to the hour before) and day-ahead (24 steps from the state filtered up to the hour before the origin,
propagated with the calendar and the observed inputs); a missing load hour skips the update. Both arms read the same
information: calendar, observed inputs over the horizon and the load measured before each origin (level P: the load
hours outside `unit['valid']` are missing observations of the comparator; the arm reads them through
`baselines.causal_series` inside `unit_arms`, as in E10). The comparator is deterministic: one draw (1, origins, 24).

Levels and units as E10 (`experiment_e10.toy_units`, `public_units`, `campus_units`): T on the new seeds 93200-93211
per kind with the E10 blocks (blind, carries the verdict); P the cases Y1, Y2, N2 and O5 (O5 descriptive), read per
case; C the four campus groups on the 48 test origins (not blind). Only the test block is scored.

Decision. E12.a: upper one-sided Diebold-Mariano-HLN test (`experiment_e10.noninferiority_rows`, i.e.
`stats.equivalence_dm(...)['p_upper']`) of the per-origin squared-error differential (arm minus comparator) summed
over the groups, against one NRMSE point converted into loss units with the comparator's NRMSE; levels T and C pool
the groups and the Holm family is the two modes (regime rows reported unadjusted); level P tests each deciding case
and the Holm family is its deciding cases x the two modes, as E10 level P. Units whose comparator failed to fit are
left out of the scored families and counted. Verdict (hypothesis matrix of v19): supported when E12.a holds in both
modes (every decision cell), partially in one (some cells), not supported in none, inconclusive when the comparator
fails in more than a quarter of the level's units or the level has no family with at least 20 test origins.
Secondary: the comparator's tau and its 95 % profile-likelihood interval over the 121 E10 time constants, the fitting
time of each arm per group, and the E9 reading-rule decision of the same world or group (level T computed on the new
worlds with `experiment_e9._toy_world_row`; levels P and C read from `pi5rc/Results/full-v18/e9.json`).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v21.md",
    "sections": ["E12"],
    "experiments": ["E12"],
    "invariants": [
        "comparator_is_one_deterministic_draw",
        "margin_uses_comparator_nrmse",
        "holm_family_is_the_two_modes",
        "failed_fits_over_a_quarter_make_the_level_inconclusive",
        "verdict_follows_hypothesis_matrix",
        "e9_reading_beside_the_comparator_tau",
        "fit_is_the_global_maximum_of_starts_and_profile",
    ],
}

import json
import math
import time
from pathlib import Path

import numpy as np

from pi5rc import assimilation as asm
from pi5rc import kalman_greybox as kg
from pi5rc.frequency_reading import MAX_RATIO

from . import experiment_e10 as e10
from .draws_exec import map_draws

LEVELS = ("T", "P", "C")
MODES = e10.MODES
PRIMARY = e10.PRIMARY
COMPARATOR = "kalman_greybox"
TOY_SEEDS = range(93200, 93212)
FAMILIES_E12A = ("pooled",)
FAILURE_SHARE = 0.25
PROFILE_SLACK = 1e-3  # a profile maximum above the four-start fit by more than this flags a missed optimum
BLIND = e10.BLIND
VERDICTS = e10.VERDICTS
E9_RECORD = Path(__file__).resolve().parents[2] / "pi5rc" / "Results" / "full-v18" / "e9.json"


def verdict_h9(rows, *, inconclusive):
    """H9: supported when E12.a holds in every decision cell (both modes; level P every deciding case and mode),
    partially in some, not supported in none, inconclusive on the matrix's conditions (the E10.a reading)."""
    return e10.verdict_h7a(rows, inconclusive=inconclusive)


# ---------------------------------------------------------------------------------------------------------------
# One unit: the arm, the comparator and the E9 reading
# ---------------------------------------------------------------------------------------------------------------

def _e9_toy_reading(seed, kind):
    """The E9 decision of a new toy world, computed with the E9 functions and their declared constants."""
    from pi5rc.frequency_reading import SURROGATES

    from . import experiment_e9 as e9

    row = e9._toy_world_row({"surrogates": SURROGATES}, {"seed": int(seed), "kind": kind})
    return {"source": "computed: experiment_e9._toy_world_row", "role": "read", "read": bool(row["read"]),
            "finished": bool(row["finished"]), "tau": row.get("tau"), "ci": row.get("ci")}


def _e9_from_record(level, name, record, source="e9.json"):
    """The E9 decision(s) of a public case (one per season for NZERTF) or a campus group, from a saved E9 record."""
    if record is None or level not in record:
        return {"source": "unavailable", "read": None}
    rows = record[level].get("cases" if level == "P" else "groups", [])
    mine = [r for r in rows if r.get("case" if level == "P" else "group") == name]
    if not mine:
        return {"source": "unavailable", "read": None}
    entries = [{"season": r.get("season"), "role": r.get("role"), "read": bool(r.get("read")),
                "tau": (r.get("frequency") or {}).get("tau"), "ci": (r.get("frequency") or {}).get("ci")} for r in mine]
    return {"source": f"read: {source}", "read": all(e["read"] for e in entries), "decisions": entries}


def comparator_arm(unit, tau_start, *, profile_taus=asm.TAU_GRID, fixed_starts=kg.FIXED_STARTS):
    """The Kalman grey-box of one unit: the maximum-likelihood fit, its profile of tau and the test forecasts.
    A fit that raises or never converges is a failure (no profile, no forecasts)."""
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    y = load if unit["valid"] is None else np.where(unit["valid"], load, np.nan)
    out = {"fit": None, "profile": None, "preds": None, "error": None}
    try:
        prob = kg.problem(y, unit["inputs"], unit["calendar"], unit["fit_mask"])
        fit = kg.fit(prob, (float(tau_start), *fixed_starts))
    except (ValueError, np.linalg.LinAlgError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
        out["fit"] = {"converged": False, "seconds": None}
        return out
    out["fit"] = fit
    if not fit["converged"]:
        return out
    prof = kg.profile(prob, fit, profile_taus)
    fit["refined_from_profile"] = False
    if prof.get("argmax_theta") is not None and prof["loglik_max"] > fit["loglik"] + PROFILE_SLACK:
        # v21: the fit is the global maximum of the four starts and the profile, re-optimised from the best point.
        refined = kg.refine(prob, fit, prof["argmax_theta"])
        if refined["loglik"] > fit["loglik"]:
            fit = refined
            prof = kg.profile(prob, fit, profile_taus)
    out["fit"], out["profile"] = fit, prof
    out["preds"] = kg.forecasts(fit, y, unit["inputs"], unit["calendar"], prob["t0"], unit["origins"]["test"])
    return out


def _unit_row(ctx, draw):
    """Arm and comparator of one unit on the test block (module level, so a spawned worker can run it)."""
    unit = ctx["units"][(draw["level"], draw["unit"])]
    clock = time.perf_counter()
    ours = e10.unit_arms(unit)
    assimilated_seconds = time.perf_counter() - clock
    memory_tau = float(ours["fits"]["memory"]["tau"])
    row = {"assimilated": {mode: ours["preds"]["test"][mode][PRIMARY] for mode in MODES},
           "meas": ours["meas"]["test"], "memory_tau": memory_tau, "assimilated_seconds": assimilated_seconds,
           "comparator": comparator_arm(unit, memory_tau, profile_taus=ctx["profile_taus"],
                                        fixed_starts=ctx["fixed_starts"])}
    if draw["level"] == "T":
        row["e9"] = _e9_toy_reading(int(str(draw["unit"]).rsplit("-", 1)[1]), unit["kind"])
    return row


# ---------------------------------------------------------------------------------------------------------------
# One level
# ---------------------------------------------------------------------------------------------------------------

def _fit_summary(row):
    comp = row["comparator"]
    fit, prof = comp["fit"] or {}, comp["profile"]
    interval = prof["interval"] if prof else None
    e9 = row.get("e9") or {"source": "unavailable", "read": None}
    licensed = e9.get("read")
    start_fit = fit.get("start_fit") or {}
    return {"converged": bool(fit.get("converged")), "tau": fit.get("tau"), "phi": fit.get("phi"),
            # v21: a unit refitted from the best profile point is reported with both time constants.
            "refined_from_profile": bool(fit.get("refined_from_profile")),
            "start_fit_tau": start_fit.get("tau"), "start_fit_loglik": start_fit.get("loglik"),
            "a1": fit.get("a1"), "a0": fit.get("a0"), "q_m": fit.get("q_m"), "q_d": fit.get("q_d"), "r": fit.get("r"),
            "loglik": fit.get("loglik"), "starts": [{k: s[k] for k in ("tau_start", "success", "message", "loglik", "tau")}
                                                    for s in fit.get("starts", [])],
            "profile_interval": interval, "profile_at_edge": prof["at_edge"] if prof else None,
            "profile_contiguous": prof["contiguous"] if prof else None,
            "profile_argmax_tau": prof.get("argmax_tau") if prof else None,
            "profile_exceeds_fit": bool(prof and fit.get("loglik") is not None
                                        and prof.get("loglik_max", fit["loglik"]) > fit["loglik"] + PROFILE_SLACK),
            "profile": {"taus": prof["taus"], "loglik": prof["loglik"], "converged": prof["converged"]} if prof else None,
            "seconds": {"comparator_fit": fit.get("seconds"), "comparator_profile": prof["seconds"] if prof else None,
                        "assimilated": row["assimilated_seconds"]},
            "memory_tau_assimilated": row["memory_tau"], "error": comp.get("error"),
            "e9_reading": e9,
            "tau_physically_read": licensed,
            "likelihood_not_licensed": bool(licensed is False and interval is not None
                                            and interval[1] / interval[0] <= MAX_RATIO)}


def level_record(level, units, rows):
    """NRMSE tables, the E12.a rows, the fits and the verdict of one level from the per-unit rows."""
    names = list(units)
    failed = [u for u in names if not rows[u]["comparator"]["fit"]["converged"]]
    scored = [u for u in names if u not in failed]
    scored_units = {u: units[u] for u in scored}
    families = e10.families_of(scored_units) if scored else {}
    meas = {u: rows[u]["meas"] for u in scored}
    arms = {mode: {PRIMARY: {u: rows[u]["assimilated"][mode] for u in scored},
                   COMPARATOR: {u: np.asarray(rows[u]["comparator"]["preds"][mode], dtype=float)[None] for u in scored}}
            for mode in MODES}
    nrmse = {mode: {arm: e10._scores(preds, meas, families, scored) for arm, preds in arms[mode].items()}
             for mode in MODES} if scored else {}
    pooled = families.get("pooled", ())
    too_few = not pooled
    share = len(failed) / len(names) if names else 1.0
    tested, decide, _ = e10.tested_families(level, scored_units, families) if pooled else ({}, (), ())
    confirmatory = decide if level == "P" else FAMILIES_E12A
    e12a = e10.noninferiority_rows({m: arms[m][PRIMARY] for m in MODES}, {m: arms[m][COMPARATOR] for m in MODES},
                                   {m: meas for m in MODES}, tested, box=COMPARATOR,
                                   confirmatory=confirmatory) if pooled else []
    over_quarter = share > FAILURE_SHARE
    verdict = {"H9": verdict_h9(e12a, inconclusive=over_quarter or too_few or not e12a)}
    fits = {u: _fit_summary(rows[u]) for u in names}
    seconds = {PRIMARY: _mean([fits[u]["seconds"]["assimilated"] for u in names]),
               COMPARATOR: _mean([fits[u]["seconds"]["comparator_fit"] for u in names]),
               f"{COMPARATOR}_profile": _mean([fits[u]["seconds"]["comparator_profile"] for u in names])}
    unit_rows = {u: {"regime": units[u]["regime"], "test_origins": int(len(units[u]["origins"]["test"])),
                     "descriptive": u not in pooled, "comparator_failed": u in failed,
                     **{k: units[u][k] for k in ("kind", "truth", "dataset") if k in units[u]}} for u in names}
    return {"blind": BLIND[level], "units": unit_rows, "families": {k: list(v) for k, v in families.items()},
            "tested_families": {k: list(v) for k, v in tested.items()}, "decision_family": list(confirmatory),
            "nrmse": nrmse, "fitting_seconds_per_group": seconds, "e12a": e12a, "fits": fits,
            "e9_reading": {u: fits[u]["e9_reading"] for u in names}, "comparator_failures": failed,
            "comparator_failure_share": share, "verdict": verdict,
            "inconclusive_reasons": {"comparator_failed_over_a_quarter": over_quarter, "fewer_than_20_origins": too_few}}


def _display(path):
    """Repository-relative form of a path inside the repository, else its name."""
    path = Path(path).resolve()
    root = E9_RECORD.parents[3]
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------------------------------------------

def _units_of(level, datasets_root, toy_seeds):
    if level == "T":
        return e10.toy_units(toy_seeds)
    if level == "P":
        return e10.public_units(datasets_root)
    if level == "C":
        return e10.campus_units(datasets_root)
    raise ValueError(f"level must be one of {LEVELS}")


def _json_safe(value):
    """JSON-native copy: numpy scalars and arrays to Python, NaN and infinities to None."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value


def run_e12(datasets_root, *, toy_seeds=TOY_SEEDS, workers=1, levels=LEVELS, profile_taus=asm.TAU_GRID,
            fixed_starts=kg.FIXED_STARTS, e9_record=E9_RECORD):
    """E12 record: per level the NRMSE tables of the arm and the comparator, the E12.a rows, the comparator fits with
    their profile intervals and fitting times, the E9 reading of each unit and the level verdict; `verdict` is level
    T's (P and C are reported beside it, not blind). `e9_record` is the saved E9 record read for levels P and C."""
    unknown = set(levels) - set(LEVELS)
    if unknown:
        raise ValueError(f"levels must be among {LEVELS}")
    units = {level: _units_of(level, datasets_root, toy_seeds) for level in levels}
    ctx = {"units": {(level, u): units[level][u] for level in levels for u in units[level]},
           "profile_taus": [float(t) for t in profile_taus], "fixed_starts": tuple(float(t) for t in fixed_starts)}
    draws = [{"level": level, "unit": u} for level in levels for u in units[level]]
    clock = time.perf_counter()
    rows = dict(zip([(d["level"], d["unit"]) for d in draws], map_draws(_unit_row, ctx, draws, workers)))
    saved = None
    if {"P", "C"} & set(levels) and e9_record is not None and Path(e9_record).exists():
        saved = json.loads(Path(e9_record).read_text())
    for (level, u), row in rows.items():
        if level != "T":
            row["e9"] = _e9_from_record(level, u, saved, _display(e9_record))
    record = {"experiment": "E12", "levels": {},
              "design": {"primary": PRIMARY, "comparator": COMPARATOR, "kappa": kg.KAPPA,
                         "starts": ["memory tau of the E10 arm", *ctx["fixed_starts"]],
                         "tau_bounds": list(kg.TAU_BOUNDS), "profile_taus": [ctx["profile_taus"][0], ctx["profile_taus"][-1],
                                                                             len(ctx["profile_taus"])],
                         "profile_cut": kg.CHI2_95, "optimizer": "L-BFGS-B on (log tau, atanh phi, log q_m, log q_d, "
                         "log r); a1 profiled out exactly", "margin_nrmse_points": e10.MARGIN_POINTS,
                         "holm_family": {"T": "two modes", "C": "two modes", "P": "deciding cases x two modes"},
                         "failure_share_inconclusive_above": FAILURE_SHARE,
                         "e9_source": {"T": "computed", "P": "e9.json", "C": "e9.json"}}}
    for level in levels:
        record["levels"][level] = level_record(level, units[level], {u: rows[(level, u)] for u in units[level]})
    record["verdict"] = {"H9": record["levels"]["T"]["verdict"]["H9"]} if "T" in record["levels"] else None
    record["seconds"] = time.perf_counter() - clock
    return _json_safe(record)


def report_rows(record):
    """The three tables of the v19 expected report as lists of rows."""
    tables = {"nrmse": [], "noninferiority": [], "time_constant": []}
    for level, rec in record["levels"].items():
        for mode, arms in rec["nrmse"].items():
            for arm, s in arms.items():
                tables["nrmse"].append({"level": level, "mode": mode, "arm": arm, "pooled": s["pooled"],
                                        "always_conditioned": s["always_conditioned"], "scheduled": s["scheduled"],
                                        "lead1_pooled": s.get("lead1_pooled"), "lead24_pooled": s.get("lead24_pooled"),
                                        "fitting_seconds_per_group": rec["fitting_seconds_per_group"].get(arm)})
        for r in rec["e12a"]:
            tables["noninferiority"].append({"level": level, "mode": r["mode"], "family": r["family"],
                                             "margin": r["margin"], "mean_differential": r["mean_differential"],
                                             "holm_p": r["holm_p"], "p_unadjusted": r["p_noninferiority"],
                                             "noninferior": r["noninferior"], "blind": rec["blind"]})
        for unit, fit in rec["fits"].items():
            tables["time_constant"].append({"level": level, "unit": unit, "comparator_tau": fit["tau"],
                                            "profile_argmax_tau": fit["profile_argmax_tau"],
                                            "profile_exceeds_fit": fit["profile_exceeds_fit"],
                                            "refined_from_profile": fit.get("refined_from_profile"),
                                            "start_fit_tau": fit.get("start_fit_tau"),
                                            "profile_interval": fit["profile_interval"],
                                            "e9_read": fit["e9_reading"].get("read"),
                                            "likelihood_not_licensed": fit["likelihood_not_licensed"],
                                            "converged": fit["converged"]})
    return tables


__all__ = [
    "COMPARATOR", "LEVELS", "PRIMARY", "TOY_SEEDS", "VERDICTS", "comparator_arm", "level_record", "report_rows",
    "run_e12", "verdict_h9",
]
