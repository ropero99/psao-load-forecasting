"""Quasi-static air-node residual, Eq. (3)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance"],
    "equations": ["3"],
    "invariants": ["air_balance_modes"],
}


def air_residual(p, surface, air, outdoor, air_gain, load):
    return p.h_is * (surface - air) + p.h_ve * (outdoor - air) + air_gain + load
