"""T3 data-methodology diagnostic of protocol v11: defects injected into a circuit-level toy, tau recovery
with and without the integration workflow. A DIAGNOSTIC: no acceptance threshold, no verdict, r17 untouched.

Declared before any draw (nothing below is tuned on a result):

* Circuit split. The T0 group energy is split into the circuits of `pi5rc.groups.FOUR_GROUPS` with the fixed
  shares `CIRCUIT_SHARES` (L 0.2/0.4/0.4, C 0.6/0.4, S and A one circuit) times a small independent noise
  (`SPLIT_NOISE`, renormalised per hour), so every group total, and therefore the true tau, is unchanged.
  The three single-phase circuits are stored as three times the phase value (as in the exported table); the
  per-phase values are returned beside them. `four_group_series` sums as given and never scales.
* Injectors (seeded, on the training block for gaps): NaN runs of 1-6 h plus a few of 12-24 h; a missing meter
  (one circuit of C or L, or a whole single-circuit group S or A); a wrong phase scale (the x3 applied again,
  x9 in total, or omitted, x1).
* Naive arm: sum of the circuits present with NaN as zero; no scale check, no dead-unit removal.
* Workflow arm, in order: (1) linear fill of gaps <= 6 h (copy of build_groups.fill_short_gaps, exploration/
  cu-bems); longer gaps are filled with the circuit's median at the same hour of the week over the training
  block (declared extension: the fit needs a finite series); (2) drop dead circuits (training-block mean below
  0.2 kWh/h, copy of MIN_MEAN_KW); (3) phase-scale check; (4) `four_group_series`; (5) missing-meter check.
* Phase-scale rule (capacity consistency). Each circuit has a reference training-block mean in kWh/h
  (`REFERENCE_GROUP_MEAN` x its share; on the real campaign it is the installed capacity, a 10-ton unit is about
  11.7 kW electric at COP 3, times the declared average load fraction; here it is the T0 toy's training mean,
  measured once with the default seed and rounded). The ratio of the circuit's training mean to its reference
  is matched to the nearest of {1/3, 1, 3} on a log scale: 3 is a duplicated x3 (x9 in total), 1/3 an omitted
  x3 (x1). The match is accepted only within a factor `RATIO_TOLERANCE` (1.5); otherwise the check returns
  None and nothing is corrected. A correction (multiply by 1/ratio) is applied only to the single-phase
  circuits `SCALED_BY_THREE_UPSTREAM`; on any other circuit a detected scale is only reported.
* Missing meter. A registered circuit that is absent, all-NaN or dropped as dead makes its group invalid: no
  series, no tau (policy "invalid", the default). Policy "rescale" instead divides the sum of the present
  circuits by their declared share.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pi5rc.forecast import make_parameters
from pi5rc.groups import FOUR_GROUPS, SCALED_BY_THREE_UPSTREAM, four_group_series
from pi5rc.loss_prior import PRIOR_V08, time_constant

from .fit_cache import cached_fit_group

CIRCUIT_SHARES = {
    "S": {"aire241administrativo": 1.0},
    "A": {"aire242administrativo": 1.0},
    "C": {"aire243clase": 0.6, "252aire": 0.4},
    "L": {"aire_lb_fisica": 0.2, "aire_lb_prototipado": 0.4, "aire_lb_quimica": 0.4},
}
SPLIT_NOISE = 0.05
REFERENCE_GROUP_MEAN = {"S": 2.2, "A": 0.9, "C": 2.2, "L": 25.0}
REFERENCE_CIRCUIT_MEAN = {c: REFERENCE_GROUP_MEAN[g] * s for g, shares in CIRCUIT_SHARES.items() for c, s in shares.items()}
CANDIDATE_RATIOS = (1 / 3, 1.0, 3.0)
RATIO_TOLERANCE = 1.5
MAX_FILL_HOURS = 6
MIN_MEAN_KWH = 0.2
DEFECTS = ("clean", "gaps", "missing_meter", "missing_group", "phase_x9", "phase_x1")
_OFFSETS = {d: 1000 * (i + 1) for i, d in enumerate(DEFECTS)}


def split_circuits(groups, seed, noise=SPLIT_NOISE):
    """(stored, phase): per-circuit series from the group series, totals preserved exactly. `stored` carries the
    x3 of the single-phase circuits; `phase` holds those circuits' per-phase values."""
    rng = np.random.default_rng(seed)
    stored = {}
    for g, shares in CIRCUIT_SHARES.items():
        total = np.asarray(groups[g], float)
        weights = np.array([s * np.maximum(1 + noise * rng.normal(size=total.shape), 0.05) for s in shares.values()])
        weights /= weights.sum(axis=0)
        for (c, _), w in zip(shares.items(), weights):
            stored[c] = total * w
    return stored, {c: stored[c] / 3.0 for c in SCALED_BY_THREE_UPSTREAM}


def inject_gaps(circuits, train, seed, n_short=12, n_long=3):
    """Copy of `circuits` with NaN runs inside the training block: `n_short` of 1-6 h and `n_long` of 12-24 h per circuit."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, x in circuits.items():
        y = np.asarray(x, float).copy()
        for length in [int(rng.integers(1, MAX_FILL_HOURS + 1)) for _ in range(n_short)] + [int(rng.integers(12, 25)) for _ in range(n_long)]:
            start = int(rng.integers(train.start + 1, train.stop - length - 1))
            y[start:start + length] = np.nan
        out[name] = y
    return out


def inject_missing_meter(circuits, seed, whole_group=False):
    """(circuits without the removed one, [removed name]): one circuit of C or L, or with `whole_group` the single
    circuit of S or A."""
    rng = np.random.default_rng(seed)
    pool = [c for g in (("S", "A") if whole_group else ("C", "L")) for c in FOUR_GROUPS[g]["circuits"]]
    name = pool[int(rng.integers(len(pool)))]
    return {k: v for k, v in circuits.items() if k != name}, [name]


def inject_phase_scale(circuits, factor):
    """Multiply the single-phase circuits by `factor`: 3 is the x3 applied again (x9), 1/3 the x3 omitted (x1)."""
    return {k: (np.asarray(v, float) * factor if k in SCALED_BY_THREE_UPSTREAM else np.asarray(v, float).copy()) for k, v in circuits.items()}


def naive_groups(circuits):
    """Naive arm: NaN counted as zero, circuits present summed, no repair; a group with no circuit is all zeros."""
    length = len(next(iter(circuits.values())))
    return {g: np.sum([np.nan_to_num(np.asarray(circuits[c], float)) for c in spec["circuits"] if c in circuits] or [np.zeros(length)], axis=0)
            for g, spec in FOUR_GROUPS.items()}


def fill_short_gaps(x, max_len=MAX_FILL_HOURS):
    """Linear interpolation of NaN runs no longer than `max_len` with a valid value on both sides (copy of
    exploration/cu-bems/build_groups.fill_short_gaps). Returns (series, filled hours)."""
    x = np.asarray(x, float).copy()
    n, i, filled = len(x), 0, 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            if 0 < i and j < n and j - i <= max_len:
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
                filled += j - i
            i = j
        else:
            i += 1
    return x, filled


def fill_long_gaps_weekly(x, train):
    """Remaining NaN replaced by the median of the same hour of the week over the training block's valid values."""
    x = np.asarray(x, float).copy()
    hours = np.arange(len(x))
    valid = np.zeros(len(x), bool)
    valid[train] = True
    valid &= ~np.isnan(x)
    filled = 0
    for k in np.flatnonzero(np.isnan(x)):
        pool = x[valid & (hours % 168 == k % 168)]
        if pool.size:
            x[k] = np.median(pool)
            filled += 1
    return x, filled


def detect_phase_scale(name, series, train):
    """Ratio (one of CANDIDATE_RATIOS) of the circuit's training mean to its reference, or None when no candidate
    lies within RATIO_TOLERANCE. 3 = duplicated x3, 1/3 = omitted x3."""
    ratio = float(np.nanmean(np.asarray(series, float)[train])) / REFERENCE_CIRCUIT_MEAN[name]
    best = min(CANDIDATE_RATIOS, key=lambda c: abs(np.log(ratio / c)))
    return best if abs(np.log(ratio / best)) <= np.log(RATIO_TOLERANCE) else None


def workflow_groups(circuits, blocks, missing_policy="invalid"):
    """Integration workflow. Returns (group series of the valid groups, report per group)."""
    if missing_policy not in ("invalid", "rescale"):
        raise ValueError("missing_policy must be 'invalid' or 'rescale'")
    train = blocks["train"]
    repaired, report = {}, {g: {"status": "valid", "filled_hours": 0, "weekly_filled_hours": 0, "dropped_dead": [],
                                "missing": [], "scale_corrections": {}, "scale_alerts": {}} for g in FOUR_GROUPS}
    for g, spec in FOUR_GROUPS.items():
        for c in spec["circuits"]:
            r = report[g]
            if c not in circuits or np.all(np.isnan(np.asarray(circuits[c], float))):
                r["missing"].append(c)
                continue
            x, n = fill_short_gaps(circuits[c])
            r["filled_hours"] += n
            x, n = fill_long_gaps_weekly(x, train)
            r["weekly_filled_hours"] += n
            if np.isnan(x).any():  # no valid training value at all for some hour of the week
                r["missing"].append(c)
                continue
            if np.mean(x[train]) < MIN_MEAN_KWH:  # a dropped dead circuit is a missing meter of its group
                r["dropped_dead"].append(c)
                r["missing"].append(c)
                continue
            ratio = detect_phase_scale(c, x, train)
            if ratio is not None and ratio != 1.0:
                if c in SCALED_BY_THREE_UPSTREAM:
                    x = x / ratio
                    r["scale_corrections"][c] = 1.0 / ratio
                else:
                    r["scale_alerts"][c] = ratio
            repaired[c] = x
    length = len(next(iter(circuits.values())))
    placeholder = {c: repaired.get(c, np.zeros(length)) for spec in FOUR_GROUPS.values() for c in spec["circuits"]}
    sums = four_group_series(placeholder)
    series = {}
    for g in FOUR_GROUPS:
        r = report[g]
        if not r["missing"]:
            series[g] = sums[g]
        elif missing_policy == "rescale" and len(r["missing"]) < len(FOUR_GROUPS[g]["circuits"]):
            series[g] = sums[g] / sum(CIRCUIT_SHARES[g][c] for c in FOUR_GROUPS[g]["circuits"] if c not in r["missing"])
            r["status"] = "rescaled_missing_meter"
        else:
            r["status"] = "invalid_missing_meter"
    return series, report


def _defective(defect, stored, blocks, seed):
    s = seed + _OFFSETS[defect]
    if defect == "clean":
        return stored
    if defect == "gaps":
        return inject_gaps(stored, blocks["train"], s)
    if defect == "missing_meter":
        return inject_missing_meter(stored, s)[0]
    if defect == "missing_group":
        return inject_missing_meter(stored, s, whole_group=True)[0]
    return inject_phase_scale(stored, 3.0 if defect == "phase_x9" else 1 / 3)


def _tau(campaign, inputs, g, seed, fit_kwargs):
    try:
        fit = cached_fit_group(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], campaign.blocks,
                               auxiliary=inputs["auxiliary"][g], seed=seed, prior=PRIOR_V08, **(fit_kwargs or {}))
        if "theta" not in fit or not np.all(np.isfinite(fit["theta"])):
            return None, "fit_failed"
        return float(time_constant(make_parameters(fit["theta"]))), "ok"
    except Exception as exc:  # a naive series can break the fit; that is a diagnostic outcome
        return None, f"fit_error: {type(exc).__name__}"


def run_t3(root, calendar_path, *, seeds=(42,), defects=DEFECTS, groups=("S", "A", "C", "L"), fit_kwargs=None, missing_policy="invalid"):
    """For each seed (an independent T0 world) and defect, fit tau on the naive and on the workflow series and
    report the relative error against the true tau per group. No threshold, no verdict."""
    from pi5rc.occupancy import load_calendar

    from .experiments import declared_inputs
    from .toy_world import make_toy_campaign

    calendar, rows = load_calendar(calendar_path), []
    for seed in seeds:
        clean, truth = make_toy_campaign(root, calendar_path, seed)
        stored, _ = split_circuits(clean.groups, seed)
        for defect in defects:
            circuits = _defective(defect, stored, clean.blocks, seed)
            naive = naive_groups(circuits)
            work, report = workflow_groups(circuits, clean.blocks, missing_policy)
            for arm, series in (("naive", naive), ("workflow", work)):
                usable = {g: series[g] for g in series if np.any(series[g]) and np.all(np.isfinite(series[g]))}
                camp = replace(clean, groups={g: usable.get(g, clean.groups[g]) for g in FOUR_GROUPS})
                inputs = declared_inputs(camp, calendar, "alternative")
                for g in groups:
                    true = float(time_constant(make_parameters(truth["parameters"][g])))
                    if g in usable:
                        tau, state = _tau(camp, inputs, g, seed, fit_kwargs)
                    else:
                        tau, state = None, report[g]["status"] if arm == "workflow" else "no_series"
                    rows.append({"seed": seed, "defect": defect, "group": g, "arm": arm, "tau_hat": tau, "tau_true": true,
                                 "rel_error": None if tau is None else abs(tau - true) / true, "state": state,
                                 "workflow_status": report[g]["status"] if arm == "workflow" else None})
    return {"rows": rows, "defects": list(defects), "missing_policy": missing_policy}
