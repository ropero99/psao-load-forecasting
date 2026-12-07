"""E9 of protocol v18: the reading rule of the time constant (proposal r18, H6; Eqs. 26-29).

The frequency fit of the conditioned transfer function and the reading rule (Ec. 29) are applied, never tuned, at
three levels, with the constants of the E9 Parameters table (pi5rc.frequency_reading):

- Level T: the seeded worlds of `toy_frf.toy_world`, kinds always / scheduled / null on the seeds 93000-93023.
  Segment length 672 h, band periods >= 12 h, threshold max(0.0858, q95 of 200 phase-randomized surrogates of the
  world, 0.448), interval ratio 4. E9.a: the lower end of the 95 per cent Clopper-Pearson interval of the read
  proportion in 'always' is at least 0.75; E9.b: the same for the abstention proportion in 'scheduled' and,
  separately, in 'null'; E9.c: the proportion of read 'always' worlds whose profile interval contains the true tau is
  at least 0.75 (reported with its Clopper-Pearson interval). Proportions are over the worlds whose fit finished.
- Level P: Annex 71 N2 and O5 with inputs [outdoor, mean setpoint], NZERTF Y1 and Y2 split into heating and cooling
  months, each on its training block; segment length 672, 336 or 168 h, the longest with at least 3 segments. The
  steady gain of N2 and O5 is read against the measured heat-transfer coefficient as a diagnostic.
- Level C: the four campus groups on the training block (4824 h), segment length 672 h; S and L carry the reading
  decision, A and C are fitted and reported as a diagnostic only.

A two-pole fit is reported beside every reading; its slow pole is read only as the lower end of its profile interval.
Levels P and C carry no verdict. Port of `scripts/run_frf_identification.py` (public_row, campus_row,
coherence_by_band, campus_reading) of the paper workspace, restricted to what E9 declares.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md",
    "sections": ["E9"],
    "experiments": ["E9"],
    "invariants": ["clopper_pearson_interval", "hypothesis_matrix_verdict", "campus_roles",
                   "level_t_summary_counts_and_criteria", "level_t_record", "levels_p_and_c_on_the_declared_data"],
}

import math
from pathlib import Path

import numpy as np
from scipy import stats

from pi5rc.frequency_reading import (LINEAR_THRESHOLD, MAX_RATIO, NULL_THRESHOLD, SEGMENT_LENGTH, SURROGATES, TAU_GRID,
                                     UPPER_PERIOD, coherence_by_band, fit_frequency, fit_two_pole, reading_rule,
                                     segments, selected_bins, surrogate_threshold)

from .draws_exec import map_draws
from .toy_frf import KINDS, harmonics, split_masks, toy_world

TOY_SEEDS = range(93000, 93024)
LEVELS = ("T", "P", "C")
CRITERION = 0.75
MIN_FINISHED = 20
ALPHA = 0.05
HTC_W_PER_K = {"N2": 107.0, "O5": 103.0}
PUBLIC_CASES = (("annex71", "N2", None), ("annex71", "O5", None), ("nzertf", "Y1", "heating"),
                ("nzertf", "Y1", "cooling"), ("nzertf", "Y2", "heating"), ("nzertf", "Y2", "cooling"))
PUBLIC_LENGTHS = (672, 336, 168)
CAMPUS_GROUPS = ("S", "L", "A", "C")
CAMPUS_READ, CAMPUS_DIAGNOSTIC = ("S", "L"), ("A", "C")
CALENDAR = "ee-ia-consumo-circuitos/calendar-2024-2025.json"
SURROGATE_SEED_P, SURROGATE_SEED_C = 7, 11  # the prototype's seeds; level T uses each world's own seed


def clopper_pearson(k, n, alpha=ALPHA):
    """Exact two-sided (1 - alpha) interval of a binomial proportion k / n; (None, None) when n is 0."""
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def verdict(criteria, finished):
    """H6 per the v18 hypothesis matrix; `finished` maps each kind to the number of worlds whose fit finished."""
    if any(finished[kind] < MIN_FINISHED for kind in KINDS):
        return "inconclusive"
    a = criteria["E9.a"]["met"]
    b = [criteria["E9.b"][kind]["met"] for kind in ("scheduled", "null")]
    if not a or not any(b):
        return "not supported"
    if all(b) and criteria["E9.c"]["met"]:
        return "supported"
    return "partially supported"


def campus_reading(group, rule_passes):
    """S and L carry the physical reading; A and C are fitted and reported as a diagnostic only."""
    role = "read" if group in CAMPUS_READ else "diagnostic"
    return role, bool(rule_passes and role == "read")


def _two_pole(fit):
    if fit is None:
        return None
    return {"tau_fast": fit["tau_fast"], "tau_slow": fit["tau_slow"], "slow_lower_bound": fit["slow_ci"][0],
            "slow_upper_bounded": not fit["slow_ci_at_edge"], "slow_share": fit["slow_share"],
            "dc_gain": fit["dc_gain"]}


def _frequency_entry(fit, null_threshold):
    """Reading of one frequency fit under (Ec. 29); None when the fit did not run (fewer than 2 segments)."""
    if fit is None:
        return None
    low, high = fit["ci"]
    return {"tau": fit["tau"], "ci": [low, high], "ci_ratio": high / low, "ci_at_edge": fit["ci_at_edge"],
            "coherence": fit["coherence"], "dc_gain": fit["dc_gain"], "direct_share": fit["direct_share"],
            "segments": fit["segments"], "rule_passes": reading_rule(fit, null_threshold)}


def _null_threshold(y, u, valid, L, surrogates, seed):
    surrogate = surrogate_threshold(y, u, valid, L, selected_bins(L, UPPER_PERIOD), n=surrogates, seed=seed)
    return surrogate, max(NULL_THRESHOLD, 1.0 if surrogate is None else surrogate)


# --- level T --------------------------------------------------------------------------------------------------------

def _toy_world_row(ctx, draw):
    """One world of level T: the frequency fit, its own surrogate null, the (Ec. 29) decision and the two-pole fit.
    Module level so a spawned worker can run it."""
    seed, kind = draw["seed"], draw["kind"]
    row = {"seed": seed, "kind": kind, "finished": False, "read": False}
    try:
        world = toy_world(seed, kind)
        fit_mask, _ = split_masks(len(world["load"]))
        y, u = world["load"], world["weather"]
        fit = fit_frequency(y, u, fit_mask, L=SEGMENT_LENGTH, upper_period=UPPER_PERIOD)
        row.update(tau_true=world["tau"], active_fraction=world["active_fraction"])
        if fit is None:
            return row
        surrogate, null = _null_threshold(y, u, fit_mask, SEGMENT_LENGTH, ctx["surrogates"], seed)
        entry = _frequency_entry(fit, null)
        two = fit_two_pole(y, u, fit_mask, domain="frequency", L=SEGMENT_LENGTH, upper_period=UPPER_PERIOD)
        row.update(finished=True, tau=entry["tau"], ci=entry["ci"], ci_ratio=entry["ci_ratio"],
                   ci_at_edge=entry["ci_at_edge"], coherence=entry["coherence"], surrogate_q95=surrogate,
                   null_threshold=null, threshold=max(null, LINEAR_THRESHOLD), read=entry["rule_passes"],
                   covers=bool(entry["ci"][0] <= world["tau"] <= entry["ci"][1]),
                   log_tau_error=math.log(entry["tau"] / world["tau"]), two_pole=_two_pole(two))
    except Exception as error:  # a failed world does not finish; the matrix counts it
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def level_t_summary(rows):
    """Per kind counts and Clopper-Pearson intervals, the criteria E9.a-E9.c and the H6 verdict."""
    kinds = {}
    for kind in KINDS:
        mine = [r for r in rows if r["kind"] == kind]
        done = [r for r in mine if r["finished"]]
        read = [r for r in done if r["read"]]
        n, k = len(done), len(read)
        entry = {"worlds": len(mine), "finished": n, "read": k, "abstained": n - k,
                 "read_proportion": k / n if n else None, "read_interval": clopper_pearson(k, n),
                 "abstain_proportion": (n - k) / n if n else None, "abstain_interval": clopper_pearson(n - k, n),
                 "median_abs_log_tau_error_among_read": float(np.median([abs(r["log_tau_error"]) for r in read]))
                 if read else None}
        covered = sum(bool(r["covers"]) for r in read)
        entry["coverage_among_read"] = {"covered": covered, "read": k, "proportion": covered / k if k else None,
                                        "interval": clopper_pearson(covered, k)}
        kinds[kind] = entry
    always = kinds["always"]
    criteria = {
        "E9.a": {"lower": always["read_interval"][0],
                 "met": always["read_interval"][0] is not None and always["read_interval"][0] >= CRITERION},
        "E9.b": {kind: {"lower": kinds[kind]["abstain_interval"][0],
                        "met": kinds[kind]["abstain_interval"][0] is not None
                        and kinds[kind]["abstain_interval"][0] >= CRITERION} for kind in ("scheduled", "null")},
        "E9.c": {"proportion": always["coverage_among_read"]["proportion"],
                 "interval": always["coverage_among_read"]["interval"],
                 "met": always["coverage_among_read"]["proportion"] is not None
                 and always["coverage_among_read"]["proportion"] >= CRITERION},
    }
    return {"kinds": kinds, "criteria": criteria,
            "verdict": verdict(criteria, {kind: kinds[kind]["finished"] for kind in KINDS})}


def run_level_t(toy_seeds=TOY_SEEDS, *, workers=1, surrogates=SURROGATES):
    draws = [{"seed": int(seed), "kind": kind} for kind in KINDS for seed in toy_seeds]
    rows = map_draws(_toy_world_row, {"surrogates": surrogates}, draws, workers)
    return {"worlds": rows, **level_t_summary(rows)}


# --- level P --------------------------------------------------------------------------------------------------------

def _public_case_row(ctx, draw):
    """One public case on its training block (and season): frequency reading, band coherence and two-pole fits."""
    from .data_public import load_public_case
    from .splits_public import case_blocks

    dataset, name, season = draw["dataset"], draw["case"], draw["season"]
    case = load_public_case(Path(ctx["datasets_root"]), dataset, name)
    y = np.asarray(case.load, dtype=float)
    n = len(y)
    annex = dataset == "annex71"
    u = np.column_stack((case.outdoor, case.setpoint)) if annex else np.asarray(case.outdoor, dtype=float)
    usable = ~np.asarray(case.mask) & np.isfinite(y) & np.all(np.isfinite(np.atleast_2d(u.T).T), axis=1)
    train = np.zeros(n, bool)
    train[case_blocks(case)["train"]] = True
    fit_mask = usable & train & (True if season is None else np.asarray(case.mode) == season)
    L = next((size for size in PUBLIC_LENGTHS if len(segments(fit_mask, size)) >= 3), PUBLIC_LENGTHS[-1])
    filled = np.where(np.isfinite(u), u, 0.0)
    fit = fit_frequency(y, filled, fit_mask, L=L, upper_period=UPPER_PERIOD)
    surrogate, null = _null_threshold(y, filled, fit_mask, L, ctx["surrogates"], SURROGATE_SEED_P)
    entry = _frequency_entry(fit, null)
    if entry is not None and annex:
        entry["G_eff_W_per_K"] = -1000 * entry["dc_gain"][0]
        entry["G_eff_over_HTC"] = entry["G_eff_W_per_K"] / HTC_W_PER_K[name]
    nz = harmonics(np.arange(n))
    two = {dom: _two_pole(fit_two_pole(y, filled, fit_mask, domain=dom, L=L, nuisance=nz, upper_period=UPPER_PERIOD))
           for dom in ("time", "frequency")}
    return {"case": name, "season": season, "role": "read", "L": L, "fit_hours": int(fit_mask.sum()),
            "segments": len(segments(fit_mask, L)), "surrogate_q95": surrogate, "null_threshold": null,
            "threshold": max(null, LINEAR_THRESHOLD), "frequency": entry,
            "read": bool(entry is not None and entry["rule_passes"]),
            "coherence_by_band": coherence_by_band(y, filled, fit_mask, L), "two_pole": two}


def run_level_p(datasets_root, *, workers=1, surrogates=SURROGATES, cases=PUBLIC_CASES):
    draws = [{"dataset": d, "case": c, "season": s} for d, c, s in cases]
    ctx = {"datasets_root": str(datasets_root), "surrogates": surrogates}
    return {"cases": map_draws(_public_case_row, ctx, draws, workers)}


# --- level C --------------------------------------------------------------------------------------------------------

def _campus_group_row(ctx, draw):
    """One campus group on the training block: the reading (S, L) or the diagnostic (A, C)."""
    group = draw["group"]
    y = np.asarray(ctx["groups"][group], dtype=float)
    n = len(y)
    u = np.asarray(ctx["outdoor"], dtype=float)
    usable = np.isfinite(y) & np.isfinite(u)
    train = np.zeros(n, bool)
    train[ctx["train"]] = True
    fit_mask = usable & train
    filled = np.where(np.isfinite(u), u, 0.0)
    cols = [harmonics(np.arange(n)), ctx["weekday"][:, None]]
    if group in CAMPUS_DIAGNOSTIC:
        cols.append(ctx["occupancy"][group][:, None])
    nz = np.hstack(cols)
    L = SEGMENT_LENGTH
    fit = fit_frequency(y, filled, fit_mask, L=L, upper_period=UPPER_PERIOD)
    surrogate, null = _null_threshold(y, filled, fit_mask, L, ctx["surrogates"], SURROGATE_SEED_C)
    entry = _frequency_entry(fit, null)
    role, read = campus_reading(group, entry is not None and entry["rule_passes"])
    two = {dom: _two_pole(fit_two_pole(y, filled, fit_mask, domain=dom, L=L, nuisance=nz, upper_period=UPPER_PERIOD))
           for dom in ("time", "frequency")}
    return {"group": group, "role": role, "L": L, "fit_hours": int(fit_mask.sum()),
            "segments": len(segments(fit_mask, L)), "surrogate_q95": surrogate, "null_threshold": null,
            "threshold": max(null, LINEAR_THRESHOLD), "frequency": entry, "read": read,
            "coherence_by_band": coherence_by_band(y, filled, fit_mask, L), "two_pole": two}


def run_level_c(datasets_root, *, workers=1, surrogates=SURROGATES, groups=CAMPUS_GROUPS):
    from pi5rc.occupancy import build_occupancy, load_calendar

    from .data_loader import load_campaign

    campaign = load_campaign(datasets_root)
    calendar = load_calendar(Path(datasets_root) / CALENDAR)
    stamps = campaign.timestamps
    day = stamps.astype("datetime64[D]")
    ctx = {"groups": {g: np.asarray(campaign.groups[g], dtype=float) for g in groups},
           "outdoor": np.asarray(campaign.outdoor, dtype=float), "train": campaign.blocks["train"],
           "weekday": ((day.astype(int) + 3) % 7 < 5).astype(float),
           "occupancy": {g: build_occupancy(stamps, g, calendar).astype(float) for g in groups if g in CAMPUS_DIAGNOSTIC},
           "surrogates": surrogates}
    return {"groups": map_draws(_campus_group_row, ctx, [{"group": g} for g in groups], workers)}


# --- the experiment -------------------------------------------------------------------------------------------------

def parameters(surrogates=SURROGATES):
    """The E9 Parameters table as run."""
    return {"segment_length": {"T": SEGMENT_LENGTH, "C": SEGMENT_LENGTH, "P": list(PUBLIC_LENGTHS)},
            "upper_period_h": UPPER_PERIOD, "excluded_bins": "each 24 h harmonic and one bin on each side",
            "null_threshold": NULL_THRESHOLD, "surrogates": surrogates, "linear_threshold": LINEAR_THRESHOLD,
            "max_ratio": MAX_RATIO, "tau_grid": [float(TAU_GRID[0]), float(TAU_GRID[-1]), len(TAU_GRID)],
            "criterion": CRITERION, "min_finished": MIN_FINISHED, "alpha": ALPHA}


def run_e9(datasets_root, *, toy_seeds=TOY_SEEDS, workers=1, surrogates=SURROGATES, levels=LEVELS):
    """E9 record: level T (worlds, per-kind proportions, criteria, verdict), level P (cases) and level C (groups).

    The record's `verdict` is the H6 verdict of level T; levels P and C carry decisions only. `datasets_root` is the
    directory holding the dataset folders; it may be None when only level T runs.
    """
    unknown = set(levels) - set(LEVELS)
    if unknown:
        raise ValueError(f"levels must be among {LEVELS}")
    record = {"parameters": parameters(surrogates)}
    if "T" in levels:
        record["T"] = run_level_t(toy_seeds, workers=workers, surrogates=surrogates)
        record["verdict"] = record["T"]["verdict"]
    if "P" in levels:
        record["P"] = run_level_p(datasets_root, workers=workers, surrogates=surrogates)
    if "C" in levels:
        record["C"] = run_level_c(datasets_root, workers=workers, surrogates=surrogates)
    return record
