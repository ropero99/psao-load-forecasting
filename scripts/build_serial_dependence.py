"""Lag-1 autocorrelation and Newey-West sensitivity of the E10 and E12 rows, from the forecasts of the full-v22 run.

The E14 rows of protocol v23 carry, beside each Diebold-Mariano decision, the lag-1 autocorrelation of the per-origin
loss differential and the Newey-West form of the same test. This script computes the same four fields for every E10
(E10.a, E10.b) and E12 (E12.a) row of Results/full-v22, on the per-origin loss differential each row's test used, with
the helpers of `pi5rc_Benchmark.stats` that E14 uses, and writes them to Results/full-v22/serial-dependence.json, keyed by
the row's pointer into its record (the `source` of its significance row). `build_significance_full.py` merges them.

Where the forecasts come from (the comparators are read from checkpoints; one E12 unit without one is recomputed):
- the black boxes of E10: the per-draw checkpoints of the full-v22 run (`_box_draw`, 19 of the 20 declared draws; the
  first draw ran outside the checkpoint folder) and the first draw from the full-v18 pilot, whose checkpoint carries the
  same context digest (the same units, data and boxes) and the same draw digest;
- the Kalman grey-box of E12 and its PSAO forecasts and measurements: the per-unit checkpoints of the full-v22 run
  (`_unit_row`); the one unit the run left without a checkpoint (toy always-93200, the first draw, run outside the
  checkpoint folder) is recomputed in memory by the same deterministic `experiment_e12._unit_row` under single-threaded
  BLAS, and its rows are filled only if they pass the same alignment proof; nothing is written back to Results;
- the PSAO (`assimilated_memory`) and the base without assimilation (`base_memory`) of E10 and the measured windows:
  `experiment_e10.unit_arms`, the deterministic computation every E10 run makes (the run never checkpoints it); the
  PSAO forecasts of the units E10 shares with E12 (levels P and C) are checked against the E12 checkpoints.

Before a row gets its fields, its recorded statistic and mean loss differential are recomputed from these forecasts
and must agree within TOLERANCE (relative to max(1, |value|)); a row that does not is left null with the reason.

E10.a and E12.a are upper one-sided non-inferiority tests: `newey_west_noninferiority` against the row's margin, as
E14 does. E10.b is the two-sided Diebold-Mariano win rule: its Newey-West form keeps that test and only replaces the
long-run variance by the Bartlett estimate `newey_west_noninferiority` returns (`long_run_variance`, which does not
depend on the margin), with the same HLN factor of one step and the t(n - 1) reference, p two-sided. As in E14 the
Newey-West p-values are raw, never Holm-adjusted: a sensitivity reported beside the decision.

Run: .venv/bin/python scripts/build_serial_dependence.py (needs the workspace datasets and the untracked checkpoints).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import t as student_t  # noqa: E402

from pi5rc import assimilation as asm  # noqa: E402
from pi5rc import kalman_greybox as kg  # noqa: E402
from pi5rc_Benchmark import experiment_e10 as e10  # noqa: E402
from pi5rc_Benchmark import experiment_e12 as e12  # noqa: E402
from pi5rc_Benchmark.draws_exec import digest_of  # noqa: E402
from pi5rc_Benchmark.poc import datasets_root  # noqa: E402
from pi5rc_Benchmark.stats import (dm_hln, equivalence_dm, lag1_autocorrelation, newey_west_noninferiority)  # noqa: E402

PRODUCT = ROOT / "pi5rc"
R = PRODUCT / "Results"
OUT = R / "full-v22" / "serial-dependence.json"
E10_RECORD, E12_RECORD = "full-v22/e10.json", "full-v22/e12.json"
E10_FOLDERS = (R / "full-v22/checkpoints/9ec07f9391/e10", R / "full-v18-pilot/checkpoints/cb1c3eae00/e10")
E12_FOLDERS = (R / "full-v22/checkpoints/9ec07f9391/e12",)
LEVELS = ("T", "P", "C")
TOLERANCE = 1e-9
FIELDS = ("lag1_autocorrelation", "newey_west_p", "newey_west_statistic", "newey_west_bandwidth")


def _rel(path):
    return str(Path(path).relative_to(ROOT))


def _checkpoint(folders, fn_name, ctx_key, draw):
    """(value, path) of the first checkpoint of `fn_name` for this context and draw, or (None, None)."""
    for folder in folders:
        path = Path(folder) / f"{fn_name}-{ctx_key}-{digest_of(draw)}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes()), path
    return None, None


def _agrees(recorded, recomputed):
    if recorded is None or recomputed is None:
        return recorded is None and recomputed is None
    return abs(recorded - recomputed) <= TOLERANCE * max(1.0, abs(recorded))


def _two_sided(nw, d):
    """Two-sided Diebold-Mariano statistic and p with the Newey-West long-run variance of `newey_west_noninferiority`."""
    n, lrv = len(d), nw["long_run_variance"]
    if lrv <= 0:
        return None, None
    statistic = float(np.mean(d) / np.sqrt(lrv / n) * np.sqrt((n - 1) / n))
    return statistic, float(2 * student_t.sf(abs(statistic), df=n - 1))


def _fields(d, margin):
    """The four fields of one row; `margin` None means the two-sided win rule (E10.b)."""
    nw = newey_west_noninferiority(d, 1.0 if margin is None else margin)
    statistic, p = _two_sided(nw, d) if margin is None else (nw["statistic_upper"], nw["p_upper"])
    return {"lag1_autocorrelation": lag1_autocorrelation(d), "newey_west_p": p, "newey_west_statistic": statistic,
            "newey_west_bandwidth": nw["bandwidth"]}


def _entry(d, recorded_statistic, recorded_effect, margin):
    """The sidecar entry of one row: its fields when the recorded statistic and effect are reproduced, else nulls."""
    statistic = (equivalence_dm(d, margin)["statistic_upper"] if margin is not None else dm_hln(d, 1)[0])
    effect = float(np.mean(d))
    alignment = {"statistic_recorded": recorded_statistic, "statistic_recomputed": statistic,
                 "effect_size_recorded": recorded_effect, "effect_size_recomputed": effect,
                 "tolerance": TOLERANCE, "origins": int(len(d))}
    if _agrees(recorded_statistic, statistic) and _agrees(recorded_effect, effect):
        return {**_fields(d, margin), "reproduced": True, "alignment": alignment}
    return {**dict.fromkeys(FIELDS), "reproduced": False, "alignment": alignment,
            "reason": "the recorded statistic or effect size is not reproduced from the checkpointed forecasts"}


def _null(reason):
    return {**dict.fromkeys(FIELDS), "reproduced": False, "reason": reason}


def e10_entries(root, record, e12_rows):
    """Entries of every E10.a and E10.b row, and the provenance of the forecasts."""
    units = {level: e10._units_of(level, root, e10.TOY_SEEDS) for level in LEVELS}
    ctx = {"units": {(level, u): units[level][u] for level in LEVELS for u in units[level]}, "boxes": e10.BOXES}
    ctx_key = digest_of(ctx)
    per_draw, used = [], []
    for draw in record["draws"]:
        value, path = _checkpoint(E10_FOLDERS, "_box_draw", ctx_key, draw)
        per_draw.append(value)
        used.append(_rel(path) if path else None)
    ours = {level: {u: e10.unit_arms(spec) for u, spec in units[level].items()} for level in LEVELS}
    # The PSAO forecasts E10 shares with E12 (same units at levels P and C) agree with the E12 checkpoints.
    shared = {}
    for level in ("P", "C"):
        for u in units[level]:
            row = e12_rows.get((level, u))
            if row is not None:
                for mode in e10.MODES:
                    gap = float(np.max(np.abs(np.asarray(row["assimilated"][mode]) - ours[level][u]["preds"]["test"][mode][e10.PRIMARY])))
                    shared[f"{level}/{u}/{mode}"] = gap
    entries = {}
    for level, lv in record["levels"].items():
        nval = {u: len(units[level][u]["origins"]["validation"]) for u in units[level]}
        meas = {u: ours[level][u]["meas"]["test"] for u in units[level]}
        primary = {m: {u: ours[level][u]["preds"]["test"][m][e10.PRIMARY] for u in units[level]} for m in e10.MODES}
        base = {m: {u: ours[level][u]["preds"]["test"][m][e10.COMPARATOR_B] for u in units[level]} for m in e10.MODES}
        for i, r in enumerate(lv["e10a"]):
            key = f"Results/{E10_RECORD}#/levels/{level}/e10a/{i}"
            members = lv["tested_families"][r["family"]]
            if any(v is None for v in per_draw):
                entries[key] = _null("a declared draw of the black boxes has no checkpoint")
                continue
            box = {u: e10._split(np.stack([v[((level, u), r["box"], r["mode"])] for v in per_draw]), nval[u], axis=1)[1]
                   for u in members}
            d = e10.differential(primary[r["mode"]], box, meas, members)
            entries[key] = _entry(d, r["statistic_upper"], r["mean_differential"], r["margin"])
        for i, r in enumerate(lv["e10b"]):
            key = f"Results/{E10_RECORD}#/levels/{level}/e10b/{i}"
            members = lv["tested_families"][r["family"]]
            d = e10.differential(primary[r["mode"]], base[r["mode"]], meas, members)
            entries[key] = _entry(d, r["statistic"], r["mean_differential"], None)
    provenance = {"context_digest": ctx_key, "box_draw_checkpoints": used,
                  "psao_and_base": "experiment_e10.unit_arms (deterministic; the run never checkpoints it)",
                  "psao_max_abs_gap_to_e12_checkpoints": shared}
    return entries, provenance


def e12_rows_of(root):
    """{(level, unit): checkpointed _unit_row or None}, with the context digest and the checkpoint of each unit."""
    units = {level: e12._units_of(level, root, e12.TOY_SEEDS) for level in LEVELS}
    ctx = {"units": {(level, u): units[level][u] for level in LEVELS for u in units[level]},
           "profile_taus": [float(t) for t in asm.TAU_GRID], "fixed_starts": tuple(float(t) for t in kg.FIXED_STARTS)}
    ctx_key = digest_of(ctx)
    rows, used = {}, {}
    for level in LEVELS:
        for u in units[level]:
            draw = {"level": level, "unit": u}
            value, path = _checkpoint(E12_FOLDERS, "_unit_row", ctx_key, draw)
            if value is None:
                # The run left no checkpoint of this unit: its row is recomputed in memory by the same deterministic
                # E12 code path (`experiment_e12._unit_row`, single-threaded BLAS), never written back to Results.
                value = e12._unit_row(ctx, draw)
                used[f"{level}/{u}"] = "recomputed in memory by experiment_e12._unit_row (no checkpoint in the full-v22 run)"
            else:
                used[f"{level}/{u}"] = _rel(path)
            rows[(level, u)] = value
    return rows, {"context_digest": ctx_key, "unit_row_checkpoints": used}


def e12_entries(record, rows):
    entries = {}
    for level, lv in record["levels"].items():
        for i, r in enumerate(lv["e12a"]):
            key = f"Results/{E12_RECORD}#/levels/{level}/e12a/{i}"
            members = lv["tested_families"][r["family"]]
            missing = [u for u in members if rows.get((level, u)) is None]
            if missing:
                entries[key] = _null(f"no checkpoint of the unit(s) {', '.join(missing)} in the full-v22 run; "
                                     "the row cannot be recomputed")
                continue
            left = {u: rows[(level, u)]["assimilated"][r["mode"]] for u in members}
            right = {u: np.asarray(rows[(level, u)]["comparator"]["preds"][r["mode"]], dtype=float)[None] for u in members}
            meas = {u: rows[(level, u)]["meas"] for u in members}
            d = e10.differential(left, right, meas, members)
            entries[key] = _entry(d, r.get("statistic_upper"), r.get("mean_differential"), r["margin"])
    return entries


def main():
    for name in ("PI5RC_FIT_CACHE_DIR", "PI5RC_CHECKPOINT_DIR"):  # read-only: no cache or checkpoint is written
        os.environ.pop(name, None)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):  # the single-threaded BLAS of the declared runs' workers
        root = datasets_root(PRODUCT)
        rec10 = json.loads((R / E10_RECORD).read_text())
        rec12 = json.loads((R / E12_RECORD).read_text())
        rows12, prov12 = e12_rows_of(root)
        entries10, prov10 = e10_entries(root, rec10, rows12)
        entries12 = e12_entries(rec12, rows12)
    entries = {**entries10, **entries12}
    out = {
        "note": ("Lag-1 autocorrelation of the per-origin loss differential and the Newey-West (Bartlett, bandwidth "
                 "int(4 (n/100)^(2/9))) form of each row's Diebold-Mariano test, for the E10 and E12 rows of "
                 "Results/full-v22, computed by scripts/build_serial_dependence.py from the checkpointed forecasts "
                 "(no comparator retrained; one E12 unit without a checkpoint recomputed in memory) with the helpers E14 uses. E10.a and E12.a: upper one-sided non-inferiority "
                 "against the row's margin; E10.b: two-sided, the long-run variance of the same helper. Raw p-values, "
                 "not Holm-adjusted, as in E14. A row is filled only when its recorded statistic and mean loss "
                 "differential are reproduced within the tolerance; otherwise its fields are null with the reason."),
        "tolerance": TOLERANCE,
        "provenance": {"e10": prov10, "e12": prov12},
        "rows": entries,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    done = sum(e["reproduced"] for e in entries.values())
    print(f"{len(entries)} rows, {done} reproduced, {len(entries) - done} null")


if __name__ == "__main__":
    main()
