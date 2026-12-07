"""Mass-node derivative, Eq. (2)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance"],
    "equations": ["2"],
    "invariants": ["mass_stability"],
}


def mass_derivative(p, outdoor, mass, surface, mass_gain):
    return (p.h_em * (outdoor - mass) + p.h_ms * (surface - mass) + mass_gain) / p.c_m
