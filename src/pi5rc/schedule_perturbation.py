"""Explicit edge perturbation and hourly overlap, A1; no cyclic array roll."""

from __future__ import annotations

__provenance__ = {
    "assumptions": ["A1"],
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Declared assumptions"],
    "equations": [],
    "invariants": ["schedule_perturbation", "schedule_shift"],
}

import numpy as np


def hourly_schedule(intervals, hour_edges, *, edge_shift_minutes):
    """Translate both edges by the stated offset; integrate occupancy per hour.

    A1 does not settle whether edges translate, expand or contract. Translation
    is an explicit argument-driven scenario, not an adopted experimental rule.
    Times are hours relative to a caller-chosen origin; intervals may cross it.
    """
    edges = np.asarray(hour_edges, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or np.any(np.diff(edges) != 1)
    ):
        raise ValueError("Provide increasing hourly bin edges")
    shifted = sorted(
        (a + edge_shift_minutes / 60, b + edge_shift_minutes / 60) for a, b in intervals
    )
    if not np.isfinite(edge_shift_minutes) or any(
        not np.isfinite(a + b) or b <= a for a, b in shifted
    ):
        raise ValueError("Supply finite nonempty operating intervals")
    if any(a2 < b1 for (_, b1), (a2, _) in zip(shifted, shifted[1:])):
        raise ValueError("Operating intervals must not overlap")
    return np.array(
        [
            sum(max(0, min(right, b) - max(left, a)) for a, b in shifted)
            for left, right in zip(edges[:-1], edges[1:])
        ]
    )


def perturb_runs(run, intervals, hour_edges):
    """Run both A1 directions independently, not copies of a nominal output."""
    return {
        minutes: run(hourly_schedule(intervals, hour_edges, edge_shift_minutes=minutes))
        for minutes in (-30, 30)
    }


def shift_schedule(occupancy, minutes):
    """Hourly occupancy of a schedule whose operating intervals are shifted by `minutes` (positive is
    later), for an hourly 0/1 `occupancy` array.

    Every maximal run of ones is an operating interval [a, b) in hours; both edges move by the same offset
    and the occupancy of each hour is the overlap of the shifted interval with it, so a half-hour shift
    leaves 0.5 in the edge hours. Intervals are clipped to the array; nothing wraps around.
    """
    o = np.asarray(occupancy)
    if o.ndim != 1 or not np.all((o == 0) | (o == 1)):
        raise ValueError("A binary hourly occupancy array is required")
    n = o.size
    padded = np.r_[0, o.astype(int), 0]
    starts = np.flatnonzero(np.diff(padded) == 1)
    stops = np.flatnonzero(np.diff(padded) == -1)
    shift = minutes / 60.0
    out = np.zeros(n)
    for a, b in zip(starts, stops):
        left, right = a + shift, b + shift
        first, last = max(int(np.floor(left)), 0), min(int(np.ceil(right)), n)
        for hour in range(first, last):
            out[hour] += max(0.0, min(right, hour + 1) - max(left, hour))
    return np.minimum(out, 1.0)
