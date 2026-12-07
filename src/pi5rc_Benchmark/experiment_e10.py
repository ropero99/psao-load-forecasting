"""E10 of protocol v18: the assimilated forecast against the black boxes (proposal r18, H7a and H7b).

Arm: the assimilated forecast of Eq. (30) on the identified-memory base (pi5rc.assimilation: calendar of hour of day by
day type plus the nominal schedule where a group has one, the outdoor temperature at the target hour and the thermal
memory with tau fitted on the training block over 121 values from 0.5 h to 2000 h, plus the autoregression on the lags
1, 2, 3, 24 and 168 h and the previous-24 h mean, fitted on the training residuals and run recursively from the load
observed before each origin). Secondary assimilated arms (calendar, static temperature, synoptic memory up to 168 h)
are reported in the NRMSE tables only. Comparators: the declared black boxes LightGBM, DLinear and the simple data-only
MLP through `experiments.baseline_predictions` with their declared draws, and persistence; for E10.b the same base
without the autoregression. Modes: one-step and day-ahead, each a (origins, 24) array as in E1 and E2.

Levels. T: worlds of kinds 'always' and 'scheduled' of `toy_frf.toy_world` on the seeds 93100 to 93111; each world is
one group; the families are pooled (all worlds), always-conditioned ('always' worlds) and scheduled (reported). The
toy blocks are train = [WARM, WARM + FIT - VALIDATION), validation = the last VALIDATION hours of the identification
block, test = the TEST hours after it; the assimilated arm, like the black boxes, is fitted on the train block only.
The toy's scheduled worlds carry their schedule as the nominal schedule column of the calendar. P: the cases Y1, Y2,
N2 and O5 through `public_campaign.to_campaign`, each one always-conditioned group; a case with fewer than 20 test
origins (O5) is descriptive and outside every family. Annex 71 cases take [outdoor, mean setpoint] as inputs (task log
L4), NZERTF the outdoor temperature; the calendar is built on the local clock; the masked load is never fitted, and at
each origin the assimilated arm reads its past load through `baselines.causal_series` (the declared S28 rule the black
boxes use), so every scored origin has a forecast. C: the campus groups S, L, A and C on the 48 test origins, with
the nominal schedule of `pi5rc.occupancy` for A and C; its contrasts are marked not blind.

Decisions. The strongest black box of a level and mode is the one with the lowest pooled NRMSE (mean over draws) on the
level's validation block, chosen before any test score is computed. E10.a: upper one-sided Diebold-Mariano-HLN test
(`stats.equivalence_dm(...)['p_upper']`) of the per-origin squared-error differential summed over the family's groups
(draws averaged within each origin) against the margin of one NRMSE point converted into loss units with the strongest
box's NRMSE of that family on the test block; Holm over the families pooled and always-conditioned x the two modes
(level P: over its deciding cases x the two modes).
E10.b: the declared win rule of E1 and E2 (Holm p < 0.05, negative statistic, moving-block interval below zero) of the
assimilated forecast against its own base, pooled (level P: per deciding case), Holm over the two modes. Regime rows outside a decision family are
reported with their unadjusted p-value. Verdicts follow the hypothesis matrix of v18; level T carries the verdict,
levels P and C are reported beside it.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md",
    "sections": ["E10"],
    "experiments": ["E10"],
    "invariants": [
        "noninferiority_margin_is_one_nrmse_point",
        "strongest_box_chosen_on_validation",
        "holm_over_families_and_modes",
        "win_rule_matches_e1_e2",
        "verdict_follows_hypothesis_matrix",
    ],
}

from pathlib import Path

import numpy as np

from pi5rc import assimilation as asm
from pi5rc import explanation

from .data_loader import Campaign
from .draws_exec import map_draws
from .experiments import DESCRIPTIVE_BELOW, MLP_SIMPLE, baseline_predictions, draw_seeds, measured_windows
from .stats import dm_hln, equivalence_dm, holm, moving_block_interval, nrmse, paired_draw_differential, pooled_nrmse

LEVELS = ("T", "P", "C")
MODES = ("one_step", "day_ahead")
BOXES = ("lightgbm", "dlinear", MLP_SIMPLE)
PRIMARY = "assimilated_memory"
COMPARATOR_B = "base_memory"
ARMS = ("assimilated_memory", "assimilated_calendar", "assimilated_static", "assimilated_memory_synoptic", COMPARATOR_B)
TOY_KINDS = ("always", "scheduled")
TOY_SEEDS = range(93100, 93112)
TOY_START = np.datetime64("2024-01-01T00", "h")  # a Monday: the toy's weekday is day % 7 < 5 from hour 0
PUBLIC_CASES = ("Y1", "Y2", "N2", "O5")
CAMPUS_GROUPS = ("S", "L", "A", "C")
REGIME_OF_KIND = {"always": "always_conditioned", "scheduled": "scheduled"}
FAMILIES = ("pooled", "always_conditioned", "scheduled")
FAMILIES_A = ("pooled", "always_conditioned")
FAMILIES_B = ("pooled",)
ALPHA = 0.05
MARGIN_POINTS = 1.0
BLOCK, REPETITIONS = 7, 2000
BLIND = {"T": True, "P": False, "C": False}  # v18 threats: public and campus test blocks were examined before the revision
VERDICTS = ("supported", "partially supported", "not supported", "inconclusive")


def _toy_module():
    """The toy worlds of E9 and E10 (other unit's fixed interface), imported only on the level-T path."""
    from . import toy_frf

    return toy_frf


# ---------------------------------------------------------------------------------------------------------------
# Statistics of the decisions
# ---------------------------------------------------------------------------------------------------------------

def noninferiority_margin(n_groups, mean_measured, nrmse_box, hours=24, points=MARGIN_POINTS):
    """Per-origin summed squared-error gap that corresponds to NRMSE_ours = NRMSE_box + `points` percentage points.

    With NRMSE = 100 sqrt(MSE) / m, the gap in MSE is m^2 ((N + 1)^2 - N^2) / 10^4; a per-origin differential sums
    `hours` x `n_groups` squared errors, so the margin is that many times the MSE gap (v18 Parameters table)."""
    return hours * n_groups * mean_measured ** 2 * ((nrmse_box + points) ** 2 - nrmse_box ** 2) / 1e4


def _draws(pred):
    """(draws, origins, horizon) view of a deterministic (origins, horizon) forecast or of stochastic draws."""
    pred = np.asarray(pred, dtype=float)
    return pred[None] if pred.ndim == 2 else pred


def unit_nrmse(pred, meas):
    """NRMSE of one group; stochastic draws score as the mean over draws (pi5rc score convention)."""
    return float(np.mean([nrmse(p, meas) for p in _draws(pred)]))


def family_nrmse(preds, meas, members):
    """Pooled NRMSE over `members`; stochastic draws score as the mean over draws of the pooled NRMSE."""
    stacks = {u: _draws(preds[u]) for u in members}
    n = len(next(iter(stacks.values())))
    return float(np.mean([pooled_nrmse({u: stacks[u][i] for u in members}, {u: meas[u] for u in members})
                          for i in range(n)]))


def differential(left, right, meas, members):
    """Per-origin squared-error differential (left minus right) summed over `members`, draws averaged within origins."""
    total = 0.0
    for u in members:
        right_draws = _draws(right[u])
        left_draws = np.repeat(np.asarray(left[u], dtype=float)[None], len(right_draws), axis=0)
        total = total + paired_draw_differential(left_draws, right_draws, meas[u])
    return np.asarray(total, dtype=float)


def strongest_box(validation_preds, validation_meas, members):
    """{box, validation_pooled_nrmse}: the box with the lowest pooled validation NRMSE among those that ran (None = failed)."""
    scores = {box: family_nrmse(preds, validation_meas, members)
              for box, preds in validation_preds.items() if preds is not None}
    return {"box": min(scores, key=scores.get) if scores else None, "validation_pooled_nrmse": scores}


def _holm_into(rows, key_p, decision=None):
    """Holm over the confirmatory rows with a defined p-value; `holm_p` stays None elsewhere."""
    idx = [i for i, r in enumerate(rows) if r["confirmatory"] and r[key_p] is not None]
    for r in rows:
        r["holm_p"] = None
    for i, adjusted in zip(idx, holm([rows[i][key_p] for i in idx]) if idx else []):
        rows[i]["holm_p"] = float(adjusted)
    if decision is not None:
        for r in rows:
            decision(r)
    return rows


def noninferiority_rows(left_by_mode, box_by_mode, meas_by_mode, families, *, box, confirmatory=FAMILIES_A):
    """E10.a rows for every mode and every family of `families` ({family: members}, members sharing their origins);
    the decision cells are `confirmatory` x MODES (Holm over them). `box` names the comparator, one name or
    {mode: name} when each mode has its own strongest box."""
    rows = []
    for mode in MODES:
        label = box[mode] if isinstance(box, dict) else box
        left, right, meas = left_by_mode[mode], box_by_mode[mode], meas_by_mode[mode]
        for family, members in families.items():
            if not members:
                continue
            m = float(np.mean(np.concatenate([np.asarray(meas[u]).ravel() for u in members])))
            box_nrmse = family_nrmse(right, meas, members)
            delta = noninferiority_margin(len(members), m, box_nrmse)
            d = differential(left, right, meas, members)
            test = equivalence_dm(d, delta)
            # Effect size of the validation scheme: the mean loss differential with its moving-block bootstrap
            # interval (same block, repetitions, alpha and seed as E10.b); descriptive, the decision stays the DM test.
            interval = moving_block_interval(d, block=min(BLOCK, len(d)), repetitions=REPETITIONS, alpha=ALPHA, seed=0)
            rows.append({"mode": mode, "family": family, "box": label, "confirmatory": family in confirmatory,
                         "origins": int(len(d)), "box_test_nrmse": box_nrmse, "mean_measured": m, "margin": float(delta),
                         "mean_differential": float(d.mean()), "interval": [float(x) for x in interval],
                         "statistic_upper": test["statistic_upper"], "p_noninferiority": test["p_upper"]})

    def decide(r):
        r["noninferior"] = None if not r["confirmatory"] else bool(r["holm_p"] is not None and r["holm_p"] < ALPHA)
    return _holm_into(rows, "p_noninferiority", decide)


def win_rows(left_by_mode, right_by_mode, meas_by_mode, families, *, comparison=f"{PRIMARY} - {COMPARATOR_B}",
             confirmatory=FAMILIES_B):
    """E10.b rows: the declared E1/E2 win rule for every family of `families`; the decision cells are
    `confirmatory` x MODES (Holm over them)."""
    rows = []
    for mode in MODES:
        left, right, meas = left_by_mode[mode], right_by_mode[mode], meas_by_mode[mode]
        for family, members in families.items():
            if not members:
                continue
            d = differential(left, right, meas, members)
            statistic, p = dm_hln(d, 1)
            interval = moving_block_interval(d, block=min(BLOCK, len(d)), repetitions=REPETITIONS, alpha=ALPHA, seed=0)
            rows.append({"mode": mode, "family": family, "comparison": comparison, "confirmatory": family in confirmatory,
                         "origins": int(len(d)), "mean_differential": float(d.mean()), "statistic": statistic,
                         "p_value": p, "interval": [float(x) for x in interval]})

    def decide(r):
        p = r["holm_p"] if r["confirmatory"] else r["p_value"]
        rule = bool(p is not None and p < ALPHA and r["statistic"] is not None and r["statistic"] < 0 and r["interval"][1] < 0)
        r["win"] = rule if r["confirmatory"] else None
        r["win_unadjusted"] = None if r["confirmatory"] else rule
    return _holm_into(rows, "p_value", decide)


def verdict_h7a(rows, *, inconclusive):
    """Supported when E10.a holds in every decision cell (both modes, pooled and always-conditioned), partially when in
    some, not supported in none, inconclusive when a black box failed or a family has fewer than 20 origins."""
    if inconclusive:
        return "inconclusive"
    cells = [bool(r["noninferior"]) for r in rows if r["confirmatory"]]
    if not cells:
        return "inconclusive"
    return "supported" if all(cells) else "partially supported" if any(cells) else "not supported"


def verdict_h7b(rows, *, inconclusive):
    """Supported when E10.b holds pooled in both modes, partially in one, not supported in none."""
    if inconclusive:
        return "inconclusive"
    cells = [bool(r["win"]) for r in rows if r["confirmatory"]]
    if not cells:
        return "inconclusive"
    return "supported" if all(cells) else "partially supported" if any(cells) else "not supported"


# ---------------------------------------------------------------------------------------------------------------
# Units of each level: one group each, with its campaign, inputs, calendar, training mask and origins
# ---------------------------------------------------------------------------------------------------------------

def _unit(name, regime, campaign, group, inputs, calendar_matrix, fit_mask, origins, valid=None, **extra):
    return {"name": name, "regime": regime, "campaign": campaign, "group": group, "inputs": inputs,
            "calendar": calendar_matrix, "fit_mask": fit_mask, "valid": valid,
            "origins": {block: np.asarray(o, dtype=int) for block, o in origins.items()}, **extra}


def toy_units(seeds=TOY_SEEDS):
    toy = _toy_module()
    warm, fit, test, validation = toy.WARM, toy.FIT, toy.TEST, toy.VALIDATION
    blocks = {"train": slice(warm, warm + fit - validation), "validation": slice(warm + fit - validation, warm + fit),
              "test": slice(warm + fit, warm + fit + test)}
    origins = {b: np.arange(blocks[b].start, blocks[b].stop - asm.HORIZON + 1, asm.HORIZON) for b in ("validation", "test")}
    units = {}
    for kind in TOY_KINDS:
        for seed in seeds:
            world = toy.toy_world(int(seed), kind)
            load = np.asarray(world["load"], dtype=float)
            n = len(load)
            stamps = TOY_START + np.arange(n).astype("timedelta64[h]")
            campaign = Campaign(timestamps=stamps, groups={"S": load}, outdoor=np.asarray(world["weather"], dtype=float),
                                outdoor_source=np.full(n, "synthetic"), blocks=dict(blocks), splits={})
            schedule = np.asarray(world["schedule"], dtype=float) if kind == "scheduled" else None
            fit_mask = np.zeros(n, bool)
            fit_mask[blocks["train"]] = True
            name = f"{kind}-{seed}"
            units[name] = _unit(name, REGIME_OF_KIND[kind], campaign, "S", campaign.outdoor,
                                asm.calendar_design(stamps, schedule), fit_mask, origins, kind=kind,
                                truth={"tau": float(world["tau"])})
    return units


def public_units(datasets_root, cases=PUBLIC_CASES):
    from .data_public import CASE_DATASET, load_public_case
    from .public_campaign import to_campaign

    units = {}
    for case_name in cases:
        case = load_public_case(datasets_root, CASE_DATASET[case_name], case_name)
        campaign, extras = to_campaign(case)
        valid = np.asarray(extras["valid"], dtype=bool)
        load = np.asarray(campaign.groups["S"], dtype=float)
        if extras["dataset"] == "annex71":
            inputs = np.column_stack((campaign.outdoor, extras["setpoint"]))
        else:
            inputs = np.asarray(campaign.outdoor, dtype=float)
        fit_mask = np.zeros(len(load), bool)
        fit_mask[campaign.blocks["train"]] = True
        fit_mask &= valid & np.isfinite(load) & np.all(np.isfinite(np.atleast_2d(inputs.T).T), axis=1)
        origins = {"validation": extras["origins"]["validation"], "test": extras["origins"]["test"]}
        units[case_name] = _unit(case_name, "always_conditioned", campaign, "S", inputs,
                                 asm.calendar_design(extras["local_timestamps"]), fit_mask, origins, valid=valid,
                                 dataset=extras["dataset"])
    return units


def campus_units(datasets_root, groups=CAMPUS_GROUPS):
    from pi5rc.groups import FOUR_GROUPS
    from pi5rc.occupancy import build_occupancy, load_calendar

    from .data_loader import load_campaign
    from .experiments import test_origins
    from .poc import CALENDAR
    from .splits import origin_indices

    root = Path(datasets_root)
    campaign = load_campaign(root)
    calendar = load_calendar(root / CALENDAR)
    origins = {"validation": origin_indices(campaign.splits, campaign.timestamps, "validation"),
               "test": test_origins(campaign)}
    units = {}
    for g in groups:
        regime = FOUR_GROUPS[g]["regime"]
        load = np.asarray(campaign.groups[g], dtype=float)
        schedule = build_occupancy(campaign.timestamps, g, calendar) if regime == "scheduled" else None
        fit_mask = np.zeros(len(load), bool)
        fit_mask[campaign.blocks["train"]] = True
        fit_mask &= np.isfinite(load)
        units[g] = _unit(g, regime, campaign, g, np.asarray(campaign.outdoor, dtype=float),
                         asm.calendar_design(campaign.timestamps, schedule), fit_mask, origins)
    return units


def families_of(units):
    """Decision families over the units with at least DESCRIPTIVE_BELOW test origins; the others are descriptive."""
    kept = [u for u, spec in units.items() if len(spec["origins"]["test"]) >= DESCRIPTIVE_BELOW]
    out = {"pooled": tuple(kept),
           "always_conditioned": tuple(u for u in kept if units[u]["regime"] == "always_conditioned"),
           "scheduled": tuple(u for u in kept if units[u]["regime"] == "scheduled")}
    return {k: v for k, v in out.items() if v}


def tested_families(level, units, families):
    """(families tested, E10.a decision families, E10.b decision families) of a level. Levels T and C test the families
    over groups that share their origins; level P tests each case on its own (its cases have unaligned origins and are
    read per case, never pooled), the cases with at least DESCRIPTIVE_BELOW test origins deciding."""
    if level != "P":
        return families, FAMILIES_A, FAMILIES_B
    kept = tuple(families.get("pooled", ()))
    return {u: (u,) for u in units}, kept, kept


# ---------------------------------------------------------------------------------------------------------------
# Forecasts: ours (deterministic, once per unit) and the black boxes (one per declared draw)
# ---------------------------------------------------------------------------------------------------------------

def _assimilated(base, load, valid, origins, phi):
    if valid is None:
        return asm.forecasts(base, load, origins, phi)
    from .baselines import causal_series

    per = [asm.forecasts(base, causal_series(load, valid, int(o)), [int(o)], phi) for o in origins]
    return {mode: np.vstack([p[mode] for p in per]) if per else np.zeros((0, asm.HORIZON)) for mode in MODES}


def unit_arms(unit):
    """Our arms of one unit at its validation and test origins, the memory fits, the AR coefficients and the
    explanation of the primary arm on the test block."""
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    valid = unit["valid"]
    y = load if valid is None else np.where(valid, load, np.nan)
    fit_mask = unit["fit_mask"]
    built = asm.physics_bases(y, unit["inputs"], unit["calendar"], fit_mask)
    preds = {block: {mode: {} for mode in MODES} for block in unit["origins"]}
    phis = {}
    for name, parts in built["bases"].items():
        base = asm.base_of(parts)
        phi = asm.ar_fit(y - base, fit_mask, asm.LAGS, asm.MEAN_WINDOW)
        phis[name] = [float(v) for v in phi]
        for block, origins in unit["origins"].items():
            out = _assimilated(base, load, valid, origins, phi)
            targets = origins[:, None] + np.arange(asm.HORIZON)
            for mode in MODES:
                preds[block][mode][f"assimilated_{name}"] = out[mode]
                if name == "memory":
                    preds[block][mode][COMPARATOR_B] = base[targets]
    test_targets = unit["origins"]["test"][:, None] + np.arange(asm.HORIZON)
    explain = {mode: explanation.summarize(built["bases"]["memory"], preds["test"][mode][PRIMARY], test_targets, y, fit_mask)
               for mode in MODES}
    meas = {block: measured_windows(load, origins) for block, origins in unit["origins"].items()}
    return {"preds": preds, "meas": meas, "explain": explain, "ar_phi": phis,
            "fits": {k: {"tau": v["tau"], "dc_gain": v["dc_gain"], "direct_share": v["direct_share"]}
                     for k, v in built["fits"].items()}}


def _box_draw(ctx, draw):
    """Every black box of every unit and mode for one declared draw, at the validation and test origins together
    (the boxes train on the train block, so the origins forecast do not change their fit). A box that raises is
    recorded by its message, never dropped silently."""
    out = {}
    for key, unit in ctx["units"].items():
        origins = np.concatenate([unit["origins"]["validation"], unit["origins"]["test"]])
        for box in ctx["boxes"]:
            for mode in MODES:
                try:
                    pred = baseline_predictions(unit["campaign"], box, mode, draw["effective_seed"], origins,
                                                groups=(unit["group"],), valid=unit["valid"])[unit["group"]]
                    out[(key, box, mode)] = np.asarray(pred, dtype=float)
                except Exception as error:  # noqa: BLE001 - a failing box makes the level inconclusive (v18 matrix)
                    out[(key, box, mode)] = f"{type(error).__name__}: {error}"
    return out


def _persistence(unit):
    origins = np.concatenate([unit["origins"]["validation"], unit["origins"]["test"]])
    return {mode: np.asarray(baseline_predictions(unit["campaign"], "persistence", mode, 0, origins,
                                                  groups=(unit["group"],), valid=unit["valid"])[unit["group"]], dtype=float)
            for mode in MODES}


def _split(pred, n_validation, axis):
    pred = np.asarray(pred, dtype=float)
    index = [slice(None)] * pred.ndim
    index[axis] = slice(0, n_validation)
    first = pred[tuple(index)]
    index[axis] = slice(n_validation, None)
    return first, pred[tuple(index)]


# ---------------------------------------------------------------------------------------------------------------
# One level
# ---------------------------------------------------------------------------------------------------------------

def _scores(preds, meas, families, units):
    out = {"group": {u: unit_nrmse(preds[u], meas[u]) for u in units}}
    for family in FAMILIES:
        out[family] = family_nrmse(preds, meas, families[family]) if family in families else None
    pooled = families.get("pooled", ())
    if pooled:
        out["lead1_pooled"] = family_nrmse({u: _draws(preds[u])[:, :, :1] for u in pooled}, {u: meas[u][:, :1] for u in pooled}, pooled)
        out["lead24_pooled"] = family_nrmse({u: _draws(preds[u])[:, :, -1:] for u in pooled}, {u: meas[u][:, -1:] for u in pooled}, pooled)
    return out


def level_record(level, units, ours, boxes_raw, persistence, n_draws):
    names = list(units)
    families = families_of(units)
    nval = {u: len(units[u]["origins"]["validation"]) for u in names}
    meas = {block: {u: ours[u]["meas"][block] for u in names} for block in ("validation", "test")}
    failures = {box: sorted({msg for (u, b, m), msgs in boxes_raw.items() if b == box for msg in msgs if isinstance(msg, str)})
                for box in BOXES}
    boxes = {block: {mode: {} for mode in MODES} for block in ("validation", "test")}
    for box in BOXES:
        for mode in MODES:
            if failures[box]:
                boxes["validation"][mode][box] = boxes["test"][mode][box] = None
                continue
            val, test = {}, {}
            for u in names:
                stack = np.stack(boxes_raw[(u, box, mode)])
                val[u], test[u] = _split(stack, nval[u], axis=1)
            boxes["validation"][mode][box], boxes["test"][mode][box] = val, test
    # The strongest box is chosen on the validation block before anything of the test block is scored.
    pooled = families.get("pooled", ())
    strongest = {mode: strongest_box(boxes["validation"][mode], meas["validation"], pooled) if pooled
                 else {"box": None, "validation_pooled_nrmse": {}} for mode in MODES}

    arms = {mode: {arm: {u: ours[u]["preds"]["test"][mode][arm] for u in names} for arm in ARMS} for mode in MODES}
    for mode in MODES:
        arms[mode]["persistence"] = {u: _split(persistence[u][mode], nval[u], axis=0)[1] for u in names}
        for box in BOXES:
            if boxes["test"][mode][box] is not None:
                arms[mode][box] = boxes["test"][mode][box]
    nrmse_table = {mode: {arm: _scores(p, meas["test"], families, names) for arm, p in arms[mode].items()} for mode in MODES}

    meas_by_mode = {mode: meas["test"] for mode in MODES}
    too_few = not pooled  # every family member has at least DESCRIPTIVE_BELOW test origins (families_of)
    chosen = {mode: strongest[mode]["box"] for mode in MODES}
    tested, decide_a, decide_b = tested_families(level, units, families)
    e10a = []
    if pooled and all(chosen.values()):
        e10a = noninferiority_rows({m: arms[m][PRIMARY] for m in MODES}, {m: arms[m][chosen[m]] for m in MODES},
                                   meas_by_mode, tested, box=chosen, confirmatory=decide_a)
    e10b = win_rows({m: arms[m][PRIMARY] for m in MODES}, {m: arms[m][COMPARATOR_B] for m in MODES},
                    meas_by_mode, tested, confirmatory=decide_b) if pooled else []
    box_failed = any(failures[b] for b in BOXES)
    inconclusive = box_failed or too_few
    verdict = {"H7a": verdict_h7a(e10a, inconclusive=inconclusive or not e10a),
               "H7b": verdict_h7b(e10b, inconclusive=inconclusive)}
    unit_rows = {}
    for u in names:
        spec = units[u]
        unit_rows[u] = {"regime": spec["regime"], "test_origins": int(len(spec["origins"]["test"])),
                        "validation_origins": int(nval[u]), "descriptive": u not in pooled,
                        "fits": ours[u]["fits"], "ar_phi": ours[u]["ar_phi"], "explain": ours[u]["explain"]}
        for key in ("kind", "truth", "dataset"):
            if key in spec:
                unit_rows[u][key] = spec[key]
    return {"blind": BLIND[level], "units": unit_rows, "families": {k: list(v) for k, v in families.items()},
            "tested_families": {k: list(v) for k, v in tested.items()},
            "decision_families": {"e10a": list(decide_a), "e10b": list(decide_b)},
            "strongest_box": strongest, "box_failures": failures, "draws": n_draws, "nrmse": nrmse_table,
            "e10a": e10a, "e10b": e10b, "verdict": verdict,
            "inconclusive_reasons": {"box_failed": box_failed, "fewer_than_20_origins": too_few}}


def _units_of(level, datasets_root, toy_seeds):
    if level == "T":
        return toy_units(toy_seeds)
    if level == "P":
        return public_units(datasets_root)
    if level == "C":
        return campus_units(datasets_root)
    raise ValueError(f"level must be one of {LEVELS}")


def run_e10(datasets_root, *, toy_seeds=TOY_SEEDS, workers=1, levels=LEVELS, draws=None):
    """E10 record: per level the NRMSE tables per group, regime and pooled, the strongest box chosen on validation,
    the E10.a and E10.b rows and the level verdicts; `verdict` is level T's (P and C are reported beside it)."""
    draws = list(draw_seeds() if draws is None else draws)
    units = {level: _units_of(level, datasets_root, toy_seeds) for level in levels}
    ours = {level: {u: unit_arms(spec) for u, spec in units[level].items()} for level in levels}
    persistence = {level: {u: _persistence(spec) for u, spec in units[level].items()} for level in levels}
    ctx = {"units": {(level, u): units[level][u] for level in levels for u in units[level]}, "boxes": BOXES}
    per_draw = map_draws(_box_draw, ctx, draws, workers)
    record = {"experiment": "E10", "draws": draws, "boxes": list(BOXES), "levels": {},
              "design": {"lags": list(asm.LAGS), "mean_window": asm.MEAN_WINDOW, "primary": PRIMARY,
                         "comparator_e10b": COMPARATOR_B, "margin_nrmse_points": MARGIN_POINTS,
                         "taus": [float(asm.TAU_GRID[0]), float(asm.TAU_GRID[-1]), int(len(asm.TAU_GRID))]}}
    for level in levels:
        raw = {(u, box, mode): [d[((level, u), box, mode)] for d in per_draw]
               for u in units[level] for box in BOXES for mode in MODES}
        record["levels"][level] = level_record(level, units[level], ours[level], raw, persistence[level], len(draws))
    record["verdict"] = record["levels"]["T"]["verdict"] if "T" in record["levels"] else None
    return record


def report_rows(record):
    """The three tables of the v18 expected report as lists of rows."""
    tables = {"nrmse": [], "noninferiority": [], "win": []}
    for level, rec in record["levels"].items():
        for mode, arms in rec["nrmse"].items():
            for arm, s in arms.items():
                tables["nrmse"].append({"level": level, "mode": mode, "arm": arm, "pooled": s["pooled"],
                                        "always_conditioned": s["always_conditioned"], "scheduled": s["scheduled"],
                                        "lead1_pooled": s.get("lead1_pooled"), "lead24_pooled": s.get("lead24_pooled")})
        for r in rec["e10a"]:
            tables["noninferiority"].append({"level": level, "mode": r["mode"], "family": r["family"], "comparator": r["box"],
                                             "margin": r["margin"], "mean_differential": r["mean_differential"],
                                             "holm_p": r["holm_p"], "p_unadjusted": r["p_noninferiority"],
                                             "noninferior": r["noninferior"], "blind": rec["blind"]})
        for r in rec["e10b"]:
            tables["win"].append({"level": level, "mode": r["mode"], "family": r["family"], "comparison": r["comparison"],
                                  "statistic": r["statistic"], "holm_p": r["holm_p"], "p_unadjusted": r["p_value"],
                                  "interval": r["interval"], "win": r["win"], "blind": rec["blind"]})
    return tables


__all__ = [
    "ARMS", "BOXES", "COMPARATOR_B", "FAMILIES_A", "FAMILIES_B", "LEVELS", "MODES", "PRIMARY", "TOY_SEEDS", "VERDICTS",
    "campus_units", "families_of", "noninferiority_margin", "noninferiority_rows", "public_units", "report_rows",
    "run_e10", "strongest_box", "toy_units", "unit_arms", "verdict_h7a", "verdict_h7b", "win_rows",
]
