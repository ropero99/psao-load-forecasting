"""E11 of protocol v18 (exploratory): the additive explanation of the assimilated forecast (proposal r18, H8).

For the primary assimilated forecast of E10 at levels T and C, the forecast of every test hour is the exact sum of the
calendar, the direct weather term, the thermal memory and the assimilated correction (Eq. 31, pi5rc.explanation).
Reported per group (level C) and per kind (level T, the mean over the worlds of each kind, every world also listed):
each part's covariance share of the forecast variation, its standard deviation on the test block, its mean absolute
contribution, and the change of level the memory supplies between the training and the test hours beside the measured
change. At level T the planted kinds give an expected direction (a larger weather share, direct plus memory, in the
always-conditioned worlds than in the scheduled ones), which is reported, not tested. No verdict.

The decomposition itself is computed inside E10 (`experiment_e10.unit_arms`, the `explain` entry of each unit), so this
experiment costs nothing beyond E10; `run_e11` reads an E10 record or the same per-level unit mapping.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md",
    "sections": ["E11"],
    "experiments": ["E11"],
    "invariants": ["shares_sum_to_one_per_group_and_kind", "no_verdict"],
}

import numpy as np

from pi5rc.explanation import PARTS

LEVELS = ("T", "C")
MODES = ("one_step", "day_ahead")
WEATHER_PARTS = ("weather_direct", "thermal_memory")


def _row(explain):
    return {"covariance_share": dict(explain["covariance_share"]), "test_std": dict(explain["test_std"]),
            "mean_abs": dict(explain["mean_abs"]),
            "level_shift_supplied_by_memory": float(explain["level_shift_vs_train"]["thermal_memory"]),
            "measured_level_shift": float(explain["measured_level_shift_vs_train"]),
            "weather_share": float(sum(explain["covariance_share"][p] for p in WEATHER_PARTS))}


def _mean_rows(rows):
    """Mean over worlds of every quantity; the mean shares still sum to one."""
    def mean_of(key):
        return {p: float(np.mean([r[key][p] for r in rows])) for p in PARTS}
    return {"worlds": len(rows), "covariance_share": mean_of("covariance_share"), "test_std": mean_of("test_std"),
            "mean_abs": mean_of("mean_abs"),
            "level_shift_supplied_by_memory": float(np.mean([r["level_shift_supplied_by_memory"] for r in rows])),
            "measured_level_shift": float(np.mean([r["measured_level_shift"] for r in rows])),
            "weather_share": float(np.mean([r["weather_share"] for r in rows]))}


def _table_row(level, name, mode, row):
    out = {"level": level, "group_or_kind": name, "mode": mode}
    out.update({f"{p}_share": row["covariance_share"][p] for p in PARTS})
    out.update(measured_level_shift=row["measured_level_shift"],
               level_shift_supplied_by_memory=row["level_shift_supplied_by_memory"])
    return out


def run_e11(e10, *, levels=LEVELS, modes=MODES):
    """E11 record from an E10 record (or {level: {"units": {name: {"regime", "kind"?, "explain"}}}}); exploratory."""
    source = e10["levels"] if "levels" in e10 else e10
    record = {"experiment": "E11", "exploratory": True, "verdict": None, "levels": {}, "table": []}
    for level in levels:
        if level not in source:
            continue
        units = source[level]["units"]
        per_unit = {name: {mode: _row(spec["explain"][mode]) for mode in modes} for name, spec in units.items()}
        if level == "T":
            kinds = sorted({spec["kind"] for spec in units.values()}, key=lambda k: (k != "always", k))
            by_kind = {kind: {mode: _mean_rows([per_unit[n][mode] for n, s in units.items() if s["kind"] == kind])
                              for mode in modes} for kind in kinds}
            direction = {}
            for mode in modes:
                always = by_kind.get("always", {}).get(mode, {}).get("weather_share")
                scheduled = by_kind.get("scheduled", {}).get(mode, {}).get("weather_share")
                direction[mode] = {"always_weather_share": always, "scheduled_weather_share": scheduled,
                                   "observed": None if always is None or scheduled is None else bool(always > scheduled),
                                   "tested": False}
            record["levels"][level] = {"by_kind": by_kind, "by_world": per_unit, "expected_direction": direction}
            record["table"].extend(_table_row(level, kind, mode, by_kind[kind][mode]) for kind in kinds for mode in modes)
        else:
            record["levels"][level] = {"by_group": per_unit,
                                       "regime": {name: spec.get("regime") for name, spec in units.items()}}
            record["table"].extend(_table_row(level, name, mode, per_unit[name][mode]) for name in units for mode in modes)
    return record


__all__ = ["LEVELS", "MODES", "run_e11"]
