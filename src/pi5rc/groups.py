"""Direct-meter aggregation with an explicit common schedule, A4-A5."""

from __future__ import annotations

__provenance__ = {
    "assumptions": ["A4", "A5"],
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance", "Declared assumptions"],
    "equations": [],
    "invariants": ["group_schedules", "four_groups"],
}

import numpy as np


def aggregate(circuits, schedules, *, directly_metered):
    """Each mapping key is one circuit. Reject inferred residual measurements."""
    if (
        not circuits
        or set(circuits) != set(schedules)
        or set(circuits) != set(directly_metered)
    ):
        raise ValueError(
            "Each circuit needs measurements, schedule and metering provenance"
        )
    if not all(directly_metered.values()):
        raise ValueError("A4 forbids residual-by-subtraction circuits")
    arrays = [np.asarray(value, dtype=float) for value in circuits.values()]
    schedule_arrays = [np.asarray(schedules[key]) for key in circuits]
    if (
        arrays[0].ndim != 1
        or arrays[0].size == 0
        or any(a.shape != arrays[0].shape or not np.all(np.isfinite(a)) for a in arrays)
    ):
        raise ValueError("Measurements must share a finite hourly time axis")
    if any(
        s.shape != arrays[0].shape or not np.array_equal(s, schedule_arrays[0])
        for s in schedule_arrays
    ):
        raise ValueError("A5 requires splitting circuits with different schedules")
    return np.sum(arrays, axis=0)


#: The four metered groups of r15. S is the server room (continuous, always conditioned), A the
#: scheduled administrative circuit, C the scheduled classrooms and L the laboratories (always
#: conditioned). Circuit names are those of the measured campaign.
FOUR_GROUPS = {
    "S": {"circuits": ("aire241administrativo",), "regime": "always_conditioned"},
    "A": {"circuits": ("aire242administrativo",), "regime": "scheduled"},
    "C": {"circuits": ("aire243clase", "252aire"), "regime": "scheduled"},
    "L": {
        "circuits": ("aire_lb_fisica", "aire_lb_prototipado", "aire_lb_quimica"),
        "regime": "always_conditioned",
    },
}

#: Circuits metered on a single phase and scaled by three UPSTREAM, in the exported table (A4,
#: balanced phases assumed, not measured). Reporting only: NOT applied in this module. Evidence:
#: every value of these three columns in consumo-circuitos.csv is a multiple of 0.03, i.e. the
#: x3 is already in the data (first row 3.12, 3.84, 2.10 = 3 x 1.04, 1.28, 0.70 of the workbook).
SCALED_BY_THREE_UPSTREAM = ("252aire", "aire_lb_fisica", "aire_lb_prototipado")

#: Excluded from the analysis (suspected clock offset of about twelve hours).
EXCLUDED_CIRCUITS = ("aire245clase",)


def four_group_series(circuit_series):
    """Sum each group's circuits exactly as given, with no extra scaling.

    `circuit_series` maps a circuit name to its hourly kWh array. The single-phase x3 of
    `SCALED_BY_THREE_UPSTREAM` is already in the exported table, so it is NOT applied here
    (applying it again would enter those circuits at x9). Excluded circuits are ignored, a
    missing circuit is an error, and every sum is of measurements, never a subtraction.
    """
    out = {}
    for name, spec in FOUR_GROUPS.items():
        missing = [c for c in spec["circuits"] if c not in circuit_series]
        if missing:
            raise ValueError(f"Group {name} needs the circuits {missing}")
        arrays = [np.asarray(circuit_series[c], dtype=float) for c in spec["circuits"]]
        if any(
            a.ndim != 1 or a.shape != arrays[0].shape or not np.all(np.isfinite(a))
            for a in arrays
        ):
            raise ValueError("Measurements must share a finite hourly time axis")
        out[name] = np.sum(arrays, axis=0)
    return out


def scheduled_groups():
    """Names of the groups that follow a schedule and have a floating mode (A and C)."""
    return tuple(n for n, s in FOUR_GROUPS.items() if s["regime"] == "scheduled")
