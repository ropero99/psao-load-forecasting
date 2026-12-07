"""Solve the same air balance in its two directions, Eqs. (4)-(5)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance"],
    "equations": ["4", "5"],
    "invariants": ["load_round_trip", "floating_zero_load"],
}

from .star_node import surface_sum


def coefficients(p):
    s = surface_sum(p)
    a = p.h_ve + p.h_w * p.h_is / s
    b = p.h_ms * p.h_is / s
    d = a + b
    if d <= 0:
        raise ValueError("Eq. (5) requires D > 0")
    return a, b, d


def conditioned_load(p, outdoor, mass, setpoint, air_gain):
    a, b, d = coefficients(p)
    return d * setpoint - a * outdoor - b * mass - air_gain


def floating_air(p, outdoor, mass, air_gain):
    a, b, d = coefficients(p)
    return (a * outdoor + b * mass + air_gain) / d


def solve(p, outdoor, mass, air_gain, *, conditioned, setpoint=None):
    if conditioned:
        if setpoint is None:
            raise ValueError("Conditioning requires an explicit setpoint")
        return setpoint, conditioned_load(p, outdoor, mass, setpoint, air_gain)
    return floating_air(p, outdoor, mass, air_gain), 0.0
