"""Eliminate the surface star node exactly, Eq. (1)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance"],
    "equations": ["1"],
    "invariants": ["star_elimination"],
}


def surface_sum(p):
    s = p.h_w + p.h_ms + p.h_is
    if s <= 0:
        raise ValueError("Eq. (1) requires S > 0")
    return s


def star_temperature(p, outdoor, mass, air):
    return (p.h_w * outdoor + p.h_ms * mass + p.h_is * air) / surface_sum(p)
