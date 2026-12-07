"""Schedule-controlled internal gains and setpoints, Eqs. (12)-(13)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Schedule, gains and setpoints"],
    "equations": ["12", "13"],
    "invariants": ["schedule_conservation"],
}

import numpy as np

#: Declared constants of r15 ('Schedule, gains and setpoints'): the occupied setpoint in degrees
#: Celsius and the split of the internal gains between the air node and the mass node of
#: ISO 13790. T_setback never enters: outside its schedule a scheduled group floats, and the
#: always-conditioned groups S and L carry o_k = 1 at every hour.
T_OCC = 24.0
F_AIR = 0.5


def schedule_values(occupancy, kappa, air_fraction, occupied, setback):
    o = np.asarray(occupancy, dtype=float)
    if not np.all(np.isfinite(o)) or np.any((o < 0) | (o > 1)):
        raise ValueError("Schedule values must lie in [0, 1]")
    if not 0 <= air_fraction <= 1 or not np.isfinite(kappa) or kappa < 0:
        raise ValueError("Gain and gain split must be nonnegative")
    internal = kappa * o
    return (
        air_fraction * internal,
        (1 - air_fraction) * internal,
        o * occupied + (1 - o) * setback,
    )
