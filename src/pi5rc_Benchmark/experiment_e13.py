"""E13 of protocol v19: where the linear structure stops travelling (proposal r19, exploratory H10; no verdict).

Arms, read on the units, origins and modes of E10 at levels P (Y1, Y2, N2, O5) and C (S, L, A, C): the assimilated
forecast of E10 (`assimilated_memory` of `experiment_e10.unit_arms`) and the strongest black box of E10 for each level
and mode, chosen exactly as E10 chooses it (`experiment_e10.strongest_box`: the lowest pooled NRMSE, mean over draws,
on the level's validation block over the units with at least 20 test origins, before any test score), with its declared
draws run through `experiment_e10._box_draw`.

Strata. On the test origins of E10, the excess of every forecast hour is our squared error minus the mean over the
draws of the box's squared error; per unit and mode it is summed by stratum: (i) load state, near-zero hours (measured
energy below 5 % of the unit's 95th percentile on its training hours, `fit_mask`) against active hours; (ii) switching
hours, whose load state differs from that of the previous hour, against the rest (an hour after an unknown, masked state
counts with the rest); (iii) terciles of the outdoor temperature, cut at the terciles of the training hours; (iv) at
NZERTF only, the heating, cooling and shoulder months of the declared labelling of `data_public.mode_by_local_month`
('other' read as shoulder). Each row reports its share of the scored hours and its share of the summed excess; both
shares sum to one within a stratifier (the excess share can be negative or above one when the excess changes sign).

Signature probe (Eq. 33, `pi5rc.signature`). The memory base of E10 plus b_h max(0, T_h - T_e) + b_c max(0, T_e - T_c),
the memory fit kept and the calendar refitted together with the two hinge columns by least squares on the training
hours, the hinge on the outdoor temperature only (Annex 71 keeps its setpoint input exactly as E10 feeds it); the AR of
E10 (lags 1, 2, 3, 24, 168 and the previous-24 h mean) refitted on its training residuals; forecasts in both modes run
as E10 runs them (masked public loads read through `baselines.causal_series`). (T_h, T_c) runs over the grid 10 to 26 C
in steps of 1 C with T_h <= T_c and is chosen per level and mode, like the strongest box, by the pooled NRMSE on the
level's validation block over the same units (ties keep the first pair in grid order). Reported: the NRMSE of the
signature arm beside the assimilated arm and the strongest box, per unit and pooled, with the chosen temperatures.

The expected direction (near-zero and switching strata carry a larger share of the excess than of the hours; the
signature lowers the NRMSE of the assimilated forecast at level P) is stated before the run and not tested.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v21.md",
    "sections": ["E13"],
    "experiments": ["E13"],
    "invariants": [
        "excess_uses_mean_over_draws_of_box_squared_error",
        "near_zero_threshold_from_training_block",
        "switching_defined_against_previous_hour",
        "shares_sum_to_one_within_stratifier",
        "balance_chosen_on_validation_only",
        "strongest_box_chosen_as_e10",
    ],
}

import math
from pathlib import Path

import numpy as np

from pi5rc import assimilation as asm
from pi5rc import signature as sig

from . import experiment_e10 as e10
from .draws_exec import map_draws
from .experiment_e10 import BOXES, MODES, PRIMARY, _split, family_nrmse, strongest_box, unit_nrmse
from .experiments import draw_seeds, measured_windows

LEVELS = ("P", "C")
NEAR_ZERO_FRACTION = 0.05
NEAR_ZERO_PERCENTILE = 95.0
STRATA = {
    "load_state": ("near_zero", "active"),
    "switching": ("switching", "rest"),
    "outdoor_tercile": ("lower", "middle", "upper"),
    "season": ("heating", "cooling", "shoulder"),
}
SEASON_OF_LABEL = {"heating": "heating", "cooling": "cooling", "other": "shoulder"}
PAIRS = sig.balance_pairs()
NOTE = ("Exploratory (H10): no verdict; the strata and the balance-temperature grid were chosen after the public cases "
        "were seen and the signature is selected on the validation block, so its gain is descriptive.")


# ---------------------------------------------------------------------------------------------------------------
# Strata of the excess
# ---------------------------------------------------------------------------------------------------------------

def excess(ours, box, meas):
    """Per-hour squared error of our forecast minus the mean over the box's draws of its squared error."""
    meas = np.asarray(meas, dtype=float)
    box_se = np.mean((e10._draws(box) - meas[None]) ** 2, axis=0)
    return (np.asarray(ours, dtype=float) - meas) ** 2 - box_se


def near_zero_threshold(load, fit_mask):
    """5 % of the 95th percentile of the load on the training hours (`fit_mask`) only."""
    load = np.asarray(load, dtype=float)
    rows = np.asarray(fit_mask, dtype=bool) & np.isfinite(load)
    return float(NEAR_ZERO_FRACTION * np.percentile(load[rows], NEAR_ZERO_PERCENTILE))


def load_states(series, threshold):
    """'near_zero' below `threshold`, 'active' otherwise, '' where the load is unknown (NaN)."""
    s = np.asarray(series, dtype=float)
    return np.where(np.isnan(s), "", np.where(s < threshold, "near_zero", "active"))


def switching_labels(series, targets, threshold):
    """'switching' where the target hour's load state differs from the previous hour's, 'rest' otherwise (also when
    either state is unknown, since no switch is then demonstrated)."""
    state = load_states(series, threshold)
    targets = np.asarray(targets, dtype=int)
    now, before = state[targets], state[targets - 1]
    return np.where((now != "") & (before != "") & (now != before), "switching", "rest")


def _series(unit):
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    return load if unit["valid"] is None else np.where(unit["valid"], load, np.nan)


def stratum_labels(unit, targets):
    """{stratifier: (origins, horizon) labels} of the target hours of one unit; 'season' only at NZERTF."""
    series = _series(unit)
    threshold = near_zero_threshold(series, unit["fit_mask"])
    outdoor = np.asarray(unit["inputs"], dtype=float)
    outdoor = outdoor if outdoor.ndim == 1 else outdoor[:, 0]
    train = unit["fit_mask"] & np.isfinite(outdoor)
    low, high = np.percentile(outdoor[train], [100 / 3, 200 / 3])
    t = outdoor[targets]
    labels = {"load_state": load_states(series, threshold)[targets],
              "switching": switching_labels(series, targets, threshold),
              "outdoor_tercile": np.where(np.isnan(t), "", np.where(t < low, "lower", np.where(t < high, "middle", "upper")))}
    if unit.get("dataset") == "nzertf" and unit.get("month_labels") is not None:
        months = np.asarray(unit["month_labels"])[targets]
        labels["season"] = np.vectorize(lambda m: SEASON_OF_LABEL.get(str(m), ""), otypes=[str])(months)
    return labels


def strata_rows(exc, labels):
    """Per stratifier and stratum: hours, share of the hours, summed excess and share of the summed excess, over the
    scored hours (finite excess) that carry a label of that stratifier. `labels` is {stratifier: (labels, strata)}."""
    exc = np.asarray(exc, dtype=float)
    rows = []
    for stratifier, (lab, strata) in labels.items():
        lab = np.asarray(lab)
        scored = np.isfinite(exc) & (lab != "")
        n, total = int(scored.sum()), float(exc[scored].sum())
        for stratum in strata:
            inside = scored & (lab == stratum)
            hours, summed = int(inside.sum()), float(exc[inside].sum())
            rows.append({"stratifier": stratifier, "stratum": stratum, "hours": hours,
                         "share_hours": hours / n if n else None, "excess": summed,
                         "share_excess": summed / total if total != 0 else None})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# The signature arm and its balance temperatures
# ---------------------------------------------------------------------------------------------------------------

def prepare(unit):
    """What every balance pair of one unit shares: the training series, the memory fit of E10 (the same
    `asm.physics_bases` call E10 makes) and the load as known at each origin (`baselines.causal_series`, as E10)."""
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    y = _series(unit)
    built = asm.physics_bases(y, unit["inputs"], unit["calendar"], unit["fit_mask"])
    causal = None
    if unit["valid"] is not None:
        from .baselines import causal_series

        causal = {block: [causal_series(load, unit["valid"], int(o)) for o in origins]
                  for block, origins in unit["origins"].items()}
    return {"unit": unit, "load": load, "y": y, "fit": built["fits"]["memory"], "causal": causal,
            "meas": {block: measured_windows(load, origins) for block, origins in unit["origins"].items()}}


def _forecast(prep, base, phi, block):
    origins = prep["unit"]["origins"][block]
    if prep["causal"] is None:
        return asm.forecasts(base, prep["load"], origins, phi)
    per = [asm.forecasts(base, s, [int(o)], phi) for s, o in zip(prep["causal"][block], origins)]
    return {mode: np.vstack([p[mode] for p in per]) if per else np.zeros((0, asm.HORIZON)) for mode in MODES}


def signature_arm(prep, pair, blocks=("validation", "test")):
    """The signature forecasts of one unit for one (T_h, T_c) at the given blocks, with its slopes and AR."""
    unit = prep["unit"]
    parts = sig.signature_components(prep["fit"], prep["y"], unit["inputs"], unit["calendar"], unit["fit_mask"], *pair)
    base = asm.base_of(parts)
    phi = asm.ar_fit(prep["y"] - base, unit["fit_mask"], asm.LAGS, asm.MEAN_WINDOW)
    return {"preds": {block: _forecast(prep, base, phi, block) for block in blocks},
            "slopes": sig.slopes(parts, unit["inputs"], *pair), "ar_phi": [float(v) for v in phi]}


def _finite_or_inf(value):
    return value if value is not None and math.isfinite(value) else math.inf


def select_balance(prepared, members, pairs=None):
    """Per mode, the (T_h, T_c) of `pairs` (default the declared grid) with the lowest pooled validation NRMSE of the
    signature arm over `members`; the test block is never read."""
    pairs = PAIRS if pairs is None else pairs
    scores = {mode: [] for mode in MODES}
    for pair in pairs:
        preds = {u: signature_arm(prepared[u], pair, blocks=("validation",))["preds"]["validation"] for u in members}
        for mode in MODES:
            score = family_nrmse({u: preds[u][mode] for u in members},
                                 {u: prepared[u]["meas"]["validation"] for u in members}, members)
            scores[mode].append(_finite_or_inf(score))
    out = {}
    for mode in MODES:
        best = int(np.argmin(scores[mode]))  # ties keep the first pair in grid order
        out[mode] = {"t_heat": pairs[best][0], "t_cool": pairs[best][1], "validation_pooled_nrmse": scores[mode][best],
                     "pairs_evaluated": len(pairs)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# One level
# ---------------------------------------------------------------------------------------------------------------

def _box_blocks(units, nval, raw):
    """E10's split of the box draws into validation and test, a failing box set to None (as `level_record`)."""
    failures = {box: sorted({msg for (u, b, m), msgs in raw.items() if b == box for msg in msgs if isinstance(msg, str)})
                for box in BOXES}
    boxes = {block: {mode: {} for mode in MODES} for block in ("validation", "test")}
    for box in BOXES:
        for mode in MODES:
            if failures[box]:
                boxes["validation"][mode][box] = boxes["test"][mode][box] = None
                continue
            val, test = {}, {}
            for u in units:
                val[u], test[u] = _split(np.stack(raw[(u, box, mode)]), nval[u], axis=1)
            boxes["validation"][mode][box], boxes["test"][mode][box] = val, test
    return boxes, failures


def level_record(units, ours, prepared, raw, n_draws):
    names = list(units)
    pooled = e10.families_of(units).get("pooled", ())
    nval = {u: len(units[u]["origins"]["validation"]) for u in names}
    meas = {block: {u: ours[u]["meas"][block] for u in names} for block in ("validation", "test")}
    boxes, failures = _box_blocks(names, nval, raw)
    # The strongest box is chosen on the validation block before anything of the test block is scored (E10).
    strongest = {mode: strongest_box(boxes["validation"][mode], meas["validation"], pooled) if pooled
                 else {"box": None, "validation_pooled_nrmse": {}} for mode in MODES}
    balance = select_balance(prepared, pooled) if pooled else {mode: None for mode in MODES}
    arms = {}
    for mode in MODES:
        if balance[mode] is not None:
            pair = (balance[mode]["t_heat"], balance[mode]["t_cool"])
            arms[pair] = arms.get(pair) or {u: signature_arm(prepared[u], pair, blocks=("test",)) for u in names}

    strata, signature = [], {}
    for mode in MODES:
        chosen = strongest[mode]["box"]
        box_test = boxes["test"][mode][chosen] if chosen else None
        ours_test = {u: ours[u]["preds"]["test"][mode][PRIMARY] for u in names}
        if box_test is not None:
            for u in names:
                targets = units[u]["origins"]["test"][:, None] + np.arange(asm.HORIZON)
                labels = stratum_labels(units[u], targets)
                rows = strata_rows(excess(ours_test[u], box_test[u], meas["test"][u]),
                                   {k: (v, STRATA[k]) for k, v in labels.items()})
                strata.extend({"unit": u, "mode": mode, **r} for r in rows)
        if balance[mode] is None:
            signature[mode] = None
            continue
        pair = (balance[mode]["t_heat"], balance[mode]["t_cool"])
        sig_test = {u: arms[pair][u]["preds"]["test"][mode] for u in names}
        per_arm = {"assimilated": ours_test, "signature": sig_test, "strongest_box": box_test}
        unit_rows = {u: {"nrmse": {arm: unit_nrmse(p[u], meas["test"][u]) if p is not None else None
                                   for arm, p in per_arm.items()},
                         **arms[pair][u]["slopes"], "ar_phi": arms[pair][u]["ar_phi"], "descriptive": u not in pooled}
                     for u in names}
        signature[mode] = {**balance[mode], "strongest_box": chosen, "units": unit_rows,
                           "pooled": {"members": list(pooled),
                                      "nrmse": {arm: family_nrmse(p, meas["test"], pooled) if p is not None else None
                                                for arm, p in per_arm.items()}}}
    return {"units": {u: {"test_origins": int(len(units[u]["origins"]["test"])), "validation_origins": int(nval[u]),
                          "descriptive": u not in pooled, "dataset": units[u].get("dataset")} for u in names},
            "pooled_members": list(pooled), "strongest_box": strongest, "box_failures": failures, "draws": n_draws,
            "strata": strata, "signature": signature}


def _season_labels(datasets_root, case_name):
    """The declared month labelling of a public case (`data_public`: 'heating', 'cooling', 'other')."""
    from .data_public import CASE_DATASET, load_public_case

    return np.asarray(load_public_case(datasets_root, CASE_DATASET[case_name], case_name).mode)


def _units_of(level, datasets_root):
    if level == "P":
        units = e10.public_units(datasets_root)
        for name, unit in units.items():
            if unit.get("dataset") == "nzertf":
                unit["month_labels"] = _season_labels(datasets_root, name)
        return units
    if level == "C":
        return e10.campus_units(datasets_root)
    raise ValueError(f"level must be one of {LEVELS}")


def _native(value):
    """JSON-native copy: numpy scalars and arrays to Python, NaN and infinities to None."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def run_e13(datasets_root, *, workers=1, levels=LEVELS, draws=None):
    """E13 record: per level the strongest box of E10, the strata rows of the excess and the signature rows; the
    experiment is exploratory, so `verdict` is None."""
    draws = list(draw_seeds() if draws is None else draws)
    units = {level: _units_of(level, datasets_root) for level in levels}
    ours = {level: {u: e10.unit_arms(spec) for u, spec in units[level].items()} for level in levels}
    prepared = {level: {u: prepare(spec) for u, spec in units[level].items()} for level in levels}
    ctx = {"units": {(level, u): units[level][u] for level in levels for u in units[level]}, "boxes": BOXES}
    per_draw = map_draws(e10._box_draw, ctx, draws, workers)
    record = {"experiment": "E13", "draws": draws, "boxes": list(BOXES), "verdict": None, "note": NOTE, "levels": {},
              "design": {"primary": PRIMARY, "lags": list(asm.LAGS), "mean_window": asm.MEAN_WINDOW,
                         "near_zero": {"fraction": NEAR_ZERO_FRACTION, "percentile": NEAR_ZERO_PERCENTILE,
                                       "block": "train"},
                         "strata": {k: list(v) for k, v in STRATA.items()},
                         "balance_grid": [float(sig.BALANCE_GRID[0]), float(sig.BALANCE_GRID[-1]), 1.0],
                         "balance_pairs": len(PAIRS), "balance_selection": "pooled validation NRMSE per level and mode"}}
    for level in levels:
        raw = {(u, box, mode): [d[((level, u), box, mode)] for d in per_draw]
               for u in units[level] for box in BOXES for mode in MODES}
        record["levels"][level] = level_record(units[level], ours[level], prepared[level], raw, len(draws))
    return _native(record)


def report_rows(record):
    """The two tables of the v19 expected report as lists of rows."""
    tables = {"strata": [], "signature": []}
    for level, rec in record["levels"].items():
        for r in rec["strata"]:
            tables["strata"].append({"level": level, "unit": r["unit"], "mode": r["mode"], "stratifier": r["stratifier"],
                                     "stratum": r["stratum"], "share_hours": r["share_hours"],
                                     "share_excess": r["share_excess"]})
        for mode, row in rec["signature"].items():
            if row is None:
                continue
            for unit, scores in list(row["units"].items()) + [("pooled", row["pooled"])]:
                tables["signature"].append({"level": level, "unit": unit, "mode": mode,
                                            "assimilated_nrmse": scores["nrmse"]["assimilated"],
                                            "signature_nrmse": scores["nrmse"]["signature"],
                                            "strongest_box_nrmse": scores["nrmse"]["strongest_box"],
                                            "strongest_box": row["strongest_box"], "t_heat": row["t_heat"],
                                            "t_cool": row["t_cool"]})
    return tables


__all__ = [
    "LEVELS", "MODES", "PAIRS", "STRATA", "excess", "level_record", "load_states", "near_zero_threshold", "prepare",
    "report_rows", "run_e13", "select_balance", "signature_arm", "strata_rows", "stratum_labels", "switching_labels",
]
