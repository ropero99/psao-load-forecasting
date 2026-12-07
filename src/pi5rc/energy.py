"""Hourly energy, Eq. (15), in kWh when power is kW and time hours."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["15"],
    "invariants": ["energy_units"],
}

import numpy as np


def hourly_energy(power_kw, dt_hours):
    if not np.isfinite(dt_hours) or dt_hours <= 0:
        raise ValueError("Duration in hours must be positive and finite")
    return np.asarray(power_kw) * dt_hours
