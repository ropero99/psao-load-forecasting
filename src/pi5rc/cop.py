"""Eq. (14) of r15: electrical power with a declared constant COP and a constant auxiliary."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["14"],
    "invariants": ["cop_power", "constant_cop"],
}

import numpy as np

#: Declared constant coefficient of performance (proposal r15, Eq. 14 and A2): a
#: convention consistent with a ten-ton unit at about 11.7 kW of electrical demand.
COP_0 = 3.0


def electrical_power_constant(load, cop0, auxiliary):
    """Eq. (14) of r15: P = |load| / COP_0 + auxiliary.

    COP_0 is a positive finite scalar and the auxiliary consumption a finite
    nonnegative constant or array. Neither the part-load ratio nor the installed
    capacity enters, because the coefficient is constant.
    """
    if not np.isscalar(cop0) or not np.isfinite(cop0) or cop0 <= 0:
        raise ValueError("COP_0 must be a positive finite scalar")
    auxiliary = np.asarray(auxiliary, dtype=float)
    if not np.all(np.isfinite(auxiliary)) or np.any(auxiliary < 0):
        raise ValueError("Auxiliary power must be finite and nonnegative")
    return np.abs(np.asarray(load, dtype=float)) / cop0 + auxiliary


def auxiliary_from_off_hours(energy, occupancy):
    """Auxiliary consumption of a scheduled group (r15, A and C): the median
    consumption in the hours with o_k = 0 of the block it is given (the training block).

    A scheduled group without off hours cannot measure it, so that is an error.
    """
    energy = np.asarray(energy, dtype=float)
    occupancy = np.asarray(occupancy)
    if energy.shape != occupancy.shape or energy.ndim != 1:
        raise ValueError("Energy and occupancy must share one hourly axis")
    off = energy[occupancy == 0]
    if off.size == 0:
        raise ValueError("A scheduled group needs off hours to measure its auxiliary consumption")
    return float(np.median(off))


def auxiliary_always_conditioned():
    """Auxiliary consumption of an always-conditioned group (r15, S and L): zero,
    because such a group has no off hours in which to measure it."""
    return 0.0


def signed_power(load, outdoor, capacity, cop_map, auxiliary):
    """Evaluate amended Eq. (14) for signed heating or cooling loads.

    The historical entry-point name describes the load, not electrical power:
    both load signs consume abs(load)/COP plus the auxiliary term in r05.
    cop_map(T_e, PLR) must be supplied. It must return a positive finite COP.
    The proposal does not imply monotonicity for an arbitrary supplied map.
    """
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("Installed capacity must be positive")
    cop = np.asarray(cop_map(outdoor, np.abs(load) / capacity), dtype=float)
    if not np.all(np.isfinite(cop)) or np.any(cop <= 0):
        raise ValueError("Supply a positive finite COP map")
    if not np.all(np.isfinite(auxiliary)) or np.any(np.asarray(auxiliary) < 0):
        raise ValueError("Auxiliary power must be finite and nonnegative")
    return np.abs(load) / cop + auxiliary


def electrical_power(load, outdoor, capacity, cop_map, auxiliary):
    """SUPERSEDED by r15 (use electrical_power_constant); kept until T4 removes it,
    because e3.py still calls it. Return nonnegative electrical power for either thermal-load sign, Eq. (14)."""
    return signed_power(load, outdoor, capacity, cop_map, auxiliary)
