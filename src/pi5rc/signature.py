"""Change-point energy signature on the memory base, Eq. (33) of proposal r19.

The signature base of a group is the identified-memory base of Eq. (30) plus the heating and cooling degree-hours
around two balance temperatures T_h <= T_c:

    E_sig_k = E_base_k + b_h max(0, T_h - T_e,k) + b_c max(0, T_e,k - T_c).

It is fitted the way `pi5rc.assimilation.physics_bases` fits the memory base: the memory (rho, d, g) comes from the
time-domain fit of Eq. (26) on the training block, unchanged, and the linear parts, the calendar together with the two
hinge columns, are refitted by least squares on the training rows of y - d u - g m. The hinge acts on the outdoor
temperature only (the first input column); a second input such as the Annex 71 setpoint stays in the direct and
memory terms exactly as the memory base has it. With both hinge columns zero (a dead band wider than every outdoor
temperature) the fit is the memory base itself. The base is the exact sum of its five parts, in the order of PARTS,
so the assimilated forecast on it is that sum plus the assimilated correction.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r19.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["33"],
    "invariants": [
        "hinge_zero_inside_dead_band_linear_outside",
        "balance_pairs_heating_not_above_cooling",
        "zero_hinges_reproduce_the_e10_base",
        "hinge_acts_on_outdoor_temperature_only",
        "additive_decomposition_exact",
    ],
}

import numpy as np

from .assimilation import linear_components, memory_components
from .frequency_reading import _columns

BALANCE_GRID = np.arange(10.0, 27.0, 1.0)  # 10 to 26 C in steps of 1 C (protocol v19, E13 parameters)
PARTS = ("calendar", "weather_direct", "thermal_memory", "heating_signature", "cooling_signature")


def balance_pairs(grid=BALANCE_GRID):
    """Every (T_h, T_c) of the grid with the heating balance not above the cooling balance, in grid order."""
    return [(float(th), float(tc)) for th in grid for tc in grid if th <= tc]


def hinge_columns(outdoor, t_heat, t_cool):
    """(heating, cooling) degree-hours max(0, T_h - T_e) and max(0, T_e - T_c); NaN where the temperature is NaN."""
    t = np.asarray(outdoor, dtype=float)
    heat = np.where(np.isnan(t), np.nan, np.maximum(0.0, t_heat - t))
    cool = np.where(np.isnan(t), np.nan, np.maximum(0.0, t - t_cool))
    return heat, cool


def signature_components(fit, y, inputs, calendar_matrix, fit_mask, t_heat, t_cool):
    """The five additive parts of Eq. (33) over every hour, given the memory fit of the group (`fit` as returned by
    `assimilation.fit_memory`, the same one the memory base uses)."""
    u2 = _columns(inputs)
    memory = memory_components(fit, y, u2, calendar_matrix, fit_mask)
    direct, thermal = memory["weather_direct"], memory["thermal_memory"]
    heat, cool = hinge_columns(u2[:, 0], t_heat, t_cool)
    linear = linear_components(np.asarray(y, dtype=float) - direct - thermal,
                               {"calendar": calendar_matrix, "heating_signature": heat[:, None],
                                "cooling_signature": cool[:, None]}, fit_mask)
    return {"calendar": linear["calendar"], "weather_direct": direct, "thermal_memory": thermal,
            "heating_signature": linear["heating_signature"], "cooling_signature": linear["cooling_signature"]}


def slopes(parts, inputs, t_heat, t_cool):
    """{b_heat, b_cool} read back from the fitted parts (the part over its hinge column where the column is
    positive); None for a hinge that is zero on every hour, whose slope the data do not define."""
    heat, cool = hinge_columns(_columns(inputs)[:, 0], t_heat, t_cool)
    out = {}
    for key, part, column in (("b_heat", parts["heating_signature"], heat), ("b_cool", parts["cooling_signature"], cool)):
        active = np.isfinite(column) & (column > 0) & np.isfinite(part)
        out[key] = float(part[active][0] / column[active][0]) if active.any() else None
    return out


__all__ = ["BALANCE_GRID", "PARTS", "balance_pairs", "hinge_columns", "signature_components", "slopes"]
