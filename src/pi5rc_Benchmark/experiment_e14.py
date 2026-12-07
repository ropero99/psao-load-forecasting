"""E14 of protocol v23: the assimilated forecast (PSAO) against stronger comparators (proposal r21, H11).

Arm: the PSAO of E10, unchanged (`experiment_e10.unit_arms`, key `assimilated_memory`). Comparators, each a contrast
of H11:
- E14.a `kalman_seasonal`: the Kalman grey-box of (Ec. 34), `kalman_greybox.seasonal_*`: the E12 comparator whose
  disturbance carries the autoregressive lags 1, 24 and 168 h (coefficients tanh(free)/3), estimated by the E12
  maximum-likelihood search (L-BFGS-B from the PSAO memory tau and 6, 48, 336 h; re-optimised from the best point of
  the profile over the 121 E10 time constants when the profile is higher); forecast the Kalman prediction.
- E14.b `sarimax`: the regression with seasonal ARMA errors of (Ec. 35) on the PSAO base regressors, exact maximum
  likelihood with the SARIMAX class of statsmodels (`sarimax_arm`).
- E14.c `lightgbm_tuned`: LightGBM with 168 lags, recursive, tuned by 50 Optuna trials per unit and mode on the
  validation block, run for the declared draws (`tuned_lightgbm`).
Ablation E14.d: the PSAO without the memory term (key `assimilated_static` of `unit_arms`: the calendar and the outdoor
temperature, with the E10 autoregression refitted on its residuals); descriptive, outside every family.

Levels and units as E10 and E12; level T on the new seeds 93300-93311 per kind (blind, carries the verdict); P the
cases Y1, Y2, N2 and O5 (O5 descriptive), read per case; C the four campus groups (not blind).

Decision. For each comparator and mode, the upper one-sided DM-HLN test of `experiment_e10.noninferiority_rows` on the
per-origin squared-error differential (PSAO minus comparator; E14.c averaged over its draws within each origin) summed
over the groups, against one NRMSE point in loss units from the comparator's NRMSE; Holm over the three comparators x
the two modes (level P: x its deciding cases). Each row carries the moving-block interval (7 origins, 2000 repetitions,
alpha 0.05, seed 0), the lag-1 autocorrelation of the differentials and the p-value of the same test with a Newey-West
long-run variance (Bartlett, bandwidth int(4 (n/100)^(2/9))), the last two as sensitivities. Units where a comparator
failed leave that comparator's contrasts and are counted; a comparator failing in more than a quarter of a level's
units, or a level without a family of at least 20 origins, makes the level inconclusive. H11: supported when all six
contrasts hold, partially when some, not supported when none; also reported per comparator.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v23.md",
    "sections": ["E14"],
    "experiments": ["E14"],
    "invariants": [
        "holm_family_is_three_comparators_by_two_modes",
        "margin_uses_the_comparator_nrmse_and_the_draw_mean",
        "ablation_is_the_psao_without_memory",
        "failed_fits_over_a_quarter_make_the_level_inconclusive",
        "verdict_follows_hypothesis_matrix",
    ],
}

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from pi5rc import assimilation as asm
from pi5rc import kalman_greybox as kg

from . import experiment_e10 as e10
from . import experiment_e12 as e12
from . import sarimax_arm
from . import tuned_lightgbm
from .draws_exec import map_draws
from .experiments import draw_seeds
from .stats import lag1_autocorrelation, moving_block_interval, newey_west_noninferiority

LEVELS = ("T", "P", "C")
MODES = e10.MODES
PRIMARY = e10.PRIMARY
ABLATION = "assimilated_static"
COMPARATORS = ("kalman_seasonal", "sarimax", "lightgbm_tuned")
CONTRAST = {"kalman_seasonal": "E14.a", "sarimax": "E14.b", "lightgbm_tuned": "E14.c"}
TOY_SEEDS = range(93300, 93312)
FAILURE_SHARE = 0.25
PROFILE_SLACK = e12.PROFILE_SLACK
ALPHA = e10.ALPHA
BLOCK, REPETITIONS = e10.BLOCK, e10.REPETITIONS
BLIND = e10.BLIND
VERDICTS = e10.VERDICTS


# ---------------------------------------------------------------------------------------------------------------
# The arms of one unit
# ---------------------------------------------------------------------------------------------------------------

def psao_row(unit):
    """The PSAO and its ablation E14.d on the test block (one `unit_arms` call), the measurements and the memory tau."""
    clock = time.perf_counter()
    ours = e10.unit_arms(unit)
    return {"psao": {m: ours["preds"]["test"][m][PRIMARY] for m in MODES},
            "ablation": {m: ours["preds"]["test"][m][ABLATION] for m in MODES},
            "meas": ours["meas"]["test"], "memory_tau": float(ours["fits"]["memory"]["tau"]),
            "seconds": time.perf_counter() - clock}


def kalman_arm(unit, tau_start, *, profile_taus=asm.TAU_GRID, fixed_starts=kg.FIXED_STARTS):
    """E14.a of one unit: the maximum-likelihood fit of (Ec. 34), its profile of tau (and the E12 global-maximum rule)
    and the test forecasts. A fit that raises or never converges is a failure (no profile, no forecasts)."""
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    y = load if unit["valid"] is None else np.where(unit["valid"], load, np.nan)
    out = {"fit": None, "profile": None, "preds": None, "error": None}
    try:
        prob = kg.problem(y, unit["inputs"], unit["calendar"], unit["fit_mask"])
        fit = kg.seasonal_fit(prob, (float(tau_start), *fixed_starts))
    except (ValueError, np.linalg.LinAlgError) as error:
        out["error"] = f"{type(error).__name__}: {error}"
        out["fit"] = {"converged": False, "seconds": None}
        return out
    out["fit"] = fit
    if not fit["converged"]:
        return out
    prof = kg.seasonal_profile(prob, fit, profile_taus)
    fit["refined_from_profile"] = False
    if prof.get("argmax_theta") is not None and prof["loglik_max"] > fit["loglik"] + PROFILE_SLACK:
        refined = kg.seasonal_refine(prob, fit, prof["argmax_theta"])
        if refined["loglik"] > fit["loglik"]:
            fit = refined
            prof = kg.seasonal_profile(prob, fit, profile_taus)
    out["fit"], out["profile"] = fit, prof
    out["preds"] = kg.seasonal_forecasts(fit, y, unit["inputs"], unit["calendar"], prob["t0"], unit["origins"]["test"])
    return out


def _psao_task(ctx, draw):
    unit = ctx["units"][(draw["level"], draw["unit"])]
    row = psao_row(unit)
    if draw["level"] == "T":
        row["e9"] = e12._e9_toy_reading(int(str(draw["unit"]).rsplit("-", 1)[1]), unit["kind"])
    return row


def _comparator_task(ctx, draw):
    """One comparator of one unit (module level, so a spawned worker can run it); `seconds` is its fitting time for
    the group, forecasts included (E14.c: the trials of both modes and the declared draws)."""
    key = (draw["level"], draw["unit"])
    unit, tau = ctx["units"][key], ctx["memory_tau"][key]
    clock = time.perf_counter()
    if draw["arm"] == "kalman_seasonal":
        out = kalman_arm(unit, tau, profile_taus=ctx["profile_taus"], fixed_starts=ctx["fixed_starts"])
    elif draw["arm"] == "sarimax":
        out = sarimax_arm.unit_arm(unit, tau)
    else:
        out = tuned_lightgbm.unit_arm(unit, ctx["draws"], n_trials=ctx["n_trials"])
        out["fit"] = {"converged": out["error"] is None and out["preds"] is not None}
    out["seconds"] = time.perf_counter() - clock
    return out


def _ok(comp):
    return comp.get("preds") is not None and bool((comp.get("fit") or {}).get("converged"))


# ---------------------------------------------------------------------------------------------------------------
# One level
# ---------------------------------------------------------------------------------------------------------------

def _decide(r):
    r["noninferior"] = None if not r["confirmatory"] else bool(r["holm_p"] is not None and r["holm_p"] < ALPHA)


def _contrast_rows(level, units, psao, comps, meas, comparator, members_ok):
    """E10.a rows of one comparator over its scored units, with the sensitivities of v23 added to every row."""
    scored = {u: units[u] for u in members_ok}
    families = e10.families_of(scored) if scored else {}
    if not families.get("pooled"):
        return []
    tested, decide, _ = e10.tested_families(level, scored, families)
    confirmatory = decide if level == "P" else ("pooled",)
    left = {m: {u: psao[u]["psao"][m] for u in members_ok} for m in MODES}
    right = {m: {u: np.asarray(comps[u][comparator]["preds"][m], dtype=float) for u in members_ok} for m in MODES}
    rows = e10.noninferiority_rows(left, right, {m: meas for m in MODES}, tested, box=comparator,
                                   confirmatory=confirmatory)
    for r in rows:
        d = e10.differential(left[r["mode"]], right[r["mode"]], meas, tested[r["family"]])
        nw = newey_west_noninferiority(d, r["margin"])
        r.update({"comparator": comparator, "contrast": CONTRAST[comparator], "lag1_autocorrelation": lag1_autocorrelation(d),
                  "newey_west_p": nw["p_upper"], "newey_west_statistic": nw["statistic_upper"],
                  "newey_west_bandwidth": nw["bandwidth"]})
    return rows


def _ablation_rows(level, units, psao, meas, families):
    """E14.d, descriptive: the NRMSE of the PSAO without memory and its mean loss differential against the PSAO
    (ablation minus PSAO; positive when the memory term helps) with the moving-block interval."""
    if not families.get("pooled"):
        return []
    tested = e10.tested_families(level, units, families)[0]
    rows = []
    for mode in MODES:
        abl = {u: psao[u]["ablation"][mode] for u in units}
        ref = {u: psao[u]["psao"][mode] for u in units}
        for family, members in tested.items():
            d = e10.differential(abl, ref, meas, members)
            rows.append({"mode": mode, "family": family, "origins": int(len(d)),
                         "nrmse": e10.family_nrmse(abl, meas, members), "psao_nrmse": e10.family_nrmse(ref, meas, members),
                         "mean_differential": float(d.mean()),
                         "interval": [float(x) for x in moving_block_interval(d, block=min(BLOCK, len(d)),
                                                                              repetitions=REPETITIONS, alpha=ALPHA, seed=0)]})
    return rows


def _kalman_summary(comp, psao_row_):
    fit, prof = comp.get("fit") or {}, comp.get("profile")
    start_fit = fit.get("start_fit") or {}
    e9 = psao_row_.get("e9") or {"source": "unavailable", "read": None}
    interval = prof["interval"] if prof else None
    return {"converged": bool(fit.get("converged")), "tau": fit.get("tau"), "coefs": fit.get("coefs"),
            "refined_from_profile": bool(fit.get("refined_from_profile")), "start_fit_tau": start_fit.get("tau"),
            "start_fit_loglik": start_fit.get("loglik"), "a1": fit.get("a1"), "a0": fit.get("a0"), "q_m": fit.get("q_m"),
            "q_d": fit.get("q_d"), "r": fit.get("r"), "loglik": fit.get("loglik"),
            "starts": [{k: s[k] for k in ("tau_start", "success", "message", "loglik", "tau")} for s in fit.get("starts", [])],
            "profile_interval": interval, "profile_argmax_tau": prof.get("argmax_tau") if prof else None,
            "profile_exceeds_fit": bool(prof and fit.get("loglik") is not None
                                        and prof.get("loglik_max", fit["loglik"]) > fit["loglik"] + PROFILE_SLACK),
            "profile": {"taus": prof["taus"], "loglik": prof["loglik"], "converged": prof["converged"]} if prof else None,
            "seconds": {"fit": fit.get("seconds"), "profile": prof["seconds"] if prof else None},
            "memory_tau_assimilated": psao_row_["memory_tau"], "error": comp.get("error"), "e9_reading": e9,
            "tau_physically_read": e9.get("read")}


def _sarimax_summary(comp):
    fit = comp.get("fit") or {}
    keys = ("converged", "message", "iterations", "params", "param_names", "arma", "sigma2", "loglik",
            "loglik_statsmodels", "order", "seasonal_order", "training_hours", "memory_tau", "seconds", "forecast_seconds")
    return {**{k: fit.get(k) for k in keys}, "error": comp.get("error")}


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def level_record(level, units, psao, comps):
    """NRMSE tables, the non-inferiority rows of the three comparators, the E14.d rows, the fits, the E14.c settings
    and the H11 verdict of one level, from the per-unit PSAO rows and comparator rows."""
    names = list(units)
    meas = {u: psao[u]["meas"] for u in names}
    failed = {c: [u for u in names if not _ok(comps[u][c])] for c in COMPARATORS}
    scored = {c: [u for u in names if u not in failed[c]] for c in COMPARATORS}
    share = {c: len(failed[c]) / len(names) if names else 1.0 for c in COMPARATORS}
    families = e10.families_of(units) if names else {}
    nrmse = {}
    for mode in MODES:
        nrmse[mode] = {}
        for arm, key in ((PRIMARY, "psao"), (ABLATION, "ablation")):
            nrmse[mode][arm] = e10._scores({u: psao[u][key][mode] for u in names}, meas, families, names) if families else None
        for c in COMPARATORS:
            su = {u: units[u] for u in scored[c]}
            fam = e10.families_of(su) if su else {}
            nrmse[mode][c] = e10._scores({u: np.asarray(comps[u][c]["preds"][mode], dtype=float) for u in scored[c]},
                                         meas, fam, scored[c]) if fam else None
    rows = []
    for c in COMPARATORS:
        rows += _contrast_rows(level, units, psao, comps, meas, c, scored[c])
    e10._holm_into(rows, "p_noninferiority", _decide)  # one Holm family: three comparators x two modes (P: x cases)
    too_few = not families.get("pooled")
    over = [c for c in COMPARATORS if share[c] > FAILURE_SHARE]
    per = {}
    for c in COMPARATORS:
        mine = [r for r in rows if r["comparator"] == c]
        per[CONTRAST[c]] = e10.verdict_h7a(mine, inconclusive=share[c] > FAILURE_SHARE or too_few or not mine)
    missing = any(not any(r["comparator"] == c for r in rows) for c in COMPARATORS)
    verdict = {"H11": e10.verdict_h7a(rows, inconclusive=bool(over) or too_few or missing), "per_comparator": per}
    seconds = {PRIMARY: _mean([psao[u]["seconds"] for u in names])}
    seconds.update({c: _mean([comps[u][c].get("seconds") for u in names]) for c in COMPARATORS})
    settings = {u: {m: {"settings": comps[u]["lightgbm_tuned"]["search"][m]["best_params"],
                        "validation_nrmse": comps[u]["lightgbm_tuned"]["search"][m]["best_value"],
                        "n_trials": comps[u]["lightgbm_tuned"]["search"][m]["n_trials"]}
                    for m in MODES if m in (comps[u]["lightgbm_tuned"].get("search") or {})} for u in names}
    unit_rows = {u: {"regime": units[u]["regime"], "test_origins": int(len(units[u]["origins"]["test"])),
                     "descriptive": u not in families.get("pooled", ()),
                     "comparator_failed": [c for c in COMPARATORS if u in failed[c]],
                     "errors": {c: comps[u][c].get("error") for c in COMPARATORS if comps[u][c].get("error")},
                     **{k: units[u][k] for k in ("kind", "truth", "dataset") if k in units[u]}} for u in names}
    return {"blind": BLIND[level], "units": unit_rows, "families": {k: list(v) for k, v in families.items()},
            "scored_units": scored, "nrmse": nrmse, "fitting_seconds_per_group": seconds, "noninferiority": rows,
            "ablation": _ablation_rows(level, units, psao, meas, families),
            "fits": {"kalman_seasonal": {u: _kalman_summary(comps[u]["kalman_seasonal"], psao[u]) for u in names},
                     "sarimax": {u: _sarimax_summary(comps[u]["sarimax"]) for u in names}},
            "e14c_settings": settings, "comparator_failures": failed, "comparator_failure_share": share,
            "verdict": verdict,
            "inconclusive_reasons": {"comparator_failed_over_a_quarter": over, "fewer_than_20_origins": too_few}}


# ---------------------------------------------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------------------------------------------

@contextmanager
def _no_fit_cache():
    """E14 runs no cached physics fit; without the cache variable `map_draws` starts every task at once instead of
    running the first one alone to seed a cache this experiment never reads."""
    saved = os.environ.pop("PI5RC_FIT_CACHE_DIR", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["PI5RC_FIT_CACHE_DIR"] = saved


def run_e14(datasets_root, *, toy_seeds=TOY_SEEDS, workers=1, levels=LEVELS, draws=None, profile_taus=asm.TAU_GRID,
            fixed_starts=kg.FIXED_STARTS, n_trials=tuned_lightgbm.TRIALS, e9_record=e12.E9_RECORD):
    """E14 record: per level the NRMSE tables of the PSAO, its ablation and the three comparators, the non-inferiority
    rows (Holm over comparators x modes) with their sensitivities, the E14.d rows, the comparator fits, the E14.c
    settings and the H11 verdict; `verdict` is level T's (P and C are reported beside it, not blind)."""
    unknown = set(levels) - set(LEVELS)
    if unknown:
        raise ValueError(f"levels must be among {LEVELS}")
    draws = list(draw_seeds() if draws is None else draws)
    clock = time.perf_counter()
    units = {level: e10._units_of(level, datasets_root, toy_seeds) for level in levels}
    keys = [(level, u) for level in levels for u in units[level]]
    flat = {k: units[k[0]][k[1]] for k in keys}
    with _no_fit_cache():
        psao = dict(zip(keys, map_draws(_psao_task, {"units": flat}, [{"level": l, "unit": u} for l, u in keys], workers)))
        ctx = {"units": flat, "memory_tau": {k: psao[k]["memory_tau"] for k in keys},
               "profile_taus": [float(t) for t in profile_taus], "fixed_starts": tuple(float(t) for t in fixed_starts),
               "draws": draws, "n_trials": int(n_trials)}
        # the longest tasks (E14.a, then E14.c) go first, so the workers stay busy to the end
        tasks = [{"level": l, "unit": u, "arm": arm} for arm in COMPARATORS for l, u in keys]
        out = map_draws(_comparator_task, ctx, tasks, workers)
    comps = {k: {} for k in keys}
    for task, row in zip(tasks, out):
        comps[(task["level"], task["unit"])][task["arm"]] = row
    saved = None
    if {"P", "C"} & set(levels) and e9_record is not None and Path(e9_record).exists():
        saved = json.loads(Path(e9_record).read_text())
    for (level, u), row in psao.items():
        if level != "T":
            row["e9"] = e12._e9_from_record(level, u, saved, e12._display(e9_record))
    record = {"experiment": "E14", "draws": draws, "levels": {},
              "design": {"primary": PRIMARY, "ablation": ABLATION, "comparators": dict(CONTRAST),
                         "margin_nrmse_points": e10.MARGIN_POINTS, "holm_family": {"T": "three comparators x two modes",
                                                                                 "C": "three comparators x two modes",
                                                                                 "P": "deciding cases x three comparators x two modes"},
                         "block_bootstrap": {"block": BLOCK, "repetitions": REPETITIONS, "alpha": ALPHA, "seed": 0},
                         "newey_west": "Bartlett, bandwidth int(4 (n/100)^(2/9))",
                         "failure_share_inconclusive_above": FAILURE_SHARE,
                         "e14a": {"lags": list(kg.DISTURBANCE_LAGS), "coefficient": "tanh(free)/3", "kappa": kg.KAPPA,
                                  "starts": ["memory tau of the PSAO", *ctx["fixed_starts"]],
                                  "profile_taus": [ctx["profile_taus"][0], ctx["profile_taus"][-1], len(ctx["profile_taus"])]},
                         "e14b": {"order": [list(sarimax_arm.ORDER[0]), 0, list(sarimax_arm.ORDER[2])],
                                  "seasonal_order": [list(sarimax_arm.SEASONAL_ORDER[0]), 0,
                                                     list(sarimax_arm.SEASONAL_ORDER[2]), sarimax_arm.SEASONAL_ORDER[3]],
                                  "estimation": "exact ML: profile over the ARMA parameters, GLS regression and scale",
                                  "statsmodels": _version("statsmodels")},
                         "e14c": {"trials": int(n_trials), "sampler": "TPE", "sampler_seed": tuned_lightgbm.SAMPLER_SEED,
                                  "search_space": {k: list(v) for k, v in tuned_lightgbm.SEARCH_SPACE.items()},
                                  "lags": tuned_lightgbm.LAGS, "optuna": _version("optuna"),
                                  "lightgbm": _version("lightgbm")}}}
    for level in levels:
        record["levels"][level] = level_record(level, units[level], {u: psao[(level, u)] for u in units[level]},
                                               {u: comps[(level, u)] for u in units[level]})
    record["verdict"] = record["levels"]["T"]["verdict"] if "T" in record["levels"] else None
    record["seconds"] = time.perf_counter() - clock
    return e12._json_safe(record)


def _version(name):
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def report_rows(record):
    """The four tables of the v23 expected report as lists of rows."""
    tables = {"nrmse": [], "noninferiority": [], "ablation": [], "settings": []}
    for level, rec in record["levels"].items():
        for mode, arms in rec["nrmse"].items():
            for arm, s in arms.items():
                if s is None:
                    continue
                tables["nrmse"].append({"level": level, "mode": mode, "arm": arm, "pooled": s["pooled"],
                                        "always_conditioned": s["always_conditioned"], "scheduled": s["scheduled"],
                                        "lead1_pooled": s.get("lead1_pooled"), "lead24_pooled": s.get("lead24_pooled"),
                                        "fitting_seconds_per_group": rec["fitting_seconds_per_group"].get(arm)})
        for r in rec["noninferiority"]:
            tables["noninferiority"].append({"level": level, "mode": r["mode"], "family": r["family"],
                                             "comparator": r["comparator"], "contrast": r["contrast"],
                                             "margin": r["margin"], "mean_differential": r["mean_differential"],
                                             "interval": r["interval"], "lag1_autocorrelation": r["lag1_autocorrelation"],
                                             "holm_p": r["holm_p"], "p_unadjusted": r["p_noninferiority"],
                                             "newey_west_p": r["newey_west_p"], "noninferior": r["noninferior"],
                                             "blind": rec["blind"]})
        for r in rec["ablation"]:
            tables["ablation"].append({"level": level, "mode": r["mode"], "family": r["family"], "nrmse": r["nrmse"],
                                       "mean_differential": r["mean_differential"], "interval": r["interval"]})
        for unit, modes in rec["e14c_settings"].items():
            for mode, s in modes.items():
                tables["settings"].append({"level": level, "unit": unit, "mode": mode, "settings": s["settings"],
                                           "validation_nrmse": s["validation_nrmse"]})
    return tables


__all__ = [
    "ABLATION", "COMPARATORS", "CONTRAST", "LEVELS", "PRIMARY", "TOY_SEEDS", "VERDICTS", "kalman_arm", "level_record",
    "psao_row", "report_rows", "run_e14",
]
