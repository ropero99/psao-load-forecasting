"""Occupancy indicator o_k of the four groups (r15 A1; protocol v08 'The study').

Groups S and L carry o_k = 1 at every hour. Group A (the administrative circuit) is 1 on weekdays
inside the opening window all year except the holidays of the calendar. Group C (the classrooms)
is 1 on weekdays inside the opening window and inside an academic term, and 0 on excluded periods
(Holy Week), on holidays and outside the terms.

Timestamp convention: the data paper states hourly accumulated energy labelled 00:00 to 23:00, so a
label is the START of its hour and the hour labelled 06:00 covers 06:00 to 07:00. The opening window
06:00 to 18:00 therefore selects the labels 6 to 17. The window and the term dates are conventions
given by the operator, not deduced from the consumption.
"""

from __future__ import annotations

__provenance__ = {
    "assumptions": ["A1"],
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Schedule, gains and setpoints", "Declared assumptions"],
    "equations": [],
    "invariants": [
        "occupancy_always_conditioned",
        "occupancy_window",
        "occupancy_terms",
        "occupancy_single_calendar",
    ],
}

import json
from pathlib import Path

import numpy as np

GROUPS = ("S", "A", "C", "L")


def load_calendar(path):
    """Read the single calendar file that holds the terms, the exclusions and the holidays."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("opening_window", "terms", "excluded_periods", "holidays"):
        if key not in data:
            raise ValueError(f"The calendar file lacks '{key}'")
    return data


def _days(dates):
    return np.array([np.datetime64(d, "D") for d in dates], dtype="datetime64[D]")


def _in_ranges(day, ranges):
    inside = np.zeros(day.shape, dtype=bool)
    for item in ranges:
        inside |= (day >= np.datetime64(item["start"], "D")) & (
            day <= np.datetime64(item["end"], "D")
        )
    return inside


def build_occupancy(timestamps, group, calendar):
    """Return o_k as an integer 0/1 array for `group` over hourly `timestamps` (datetime64[h])."""
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group!r}; expected one of {GROUPS}")
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    if group in ("S", "L"):
        return np.ones(stamps.shape, dtype=int)
    day = stamps.astype("datetime64[D]")
    hour = (stamps - day.astype("datetime64[h]")).astype(int)
    weekday = (day.astype(int) + 3) % 7  # 1970-01-01 was a Thursday
    window = calendar["opening_window"]
    inside_window = (
        np.isin(weekday, window["weekdays"])
        & (hour >= window["start_hour"])
        & (hour < window["end_hour"])
    )
    holiday = np.isin(
        day, _days([h["date"] for h in calendar["holidays"] if h.get("status") == "read"])
    )
    open_hours = inside_window & ~holiday
    if group == "A":
        return open_hours.astype(int)
    in_term = _in_ranges(day, calendar["terms"]) & ~_in_ranges(
        day, calendar["excluded_periods"]
    )
    return (open_hours & in_term).astype(int)
