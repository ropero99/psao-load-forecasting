"""Distinct conditioned and floating damping, Eqs. (6)-(7)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Hourly discretization"],
    "equations": ["6", "7"],
    "invariants": ["distinct_dampings"],
}

from .load_solve import coefficients
from .star_node import surface_sum


def dampings(p):
    s = surface_sum(p)
    _, b, d = coefficients(p)
    kc = p.h_em + p.h_ms * (1 - p.h_ms / s)
    kf = kc - b * b / d
    if kf <= 0:
        raise ValueError("The revision requires K_f > 0 at every evaluation")
    return kc, kf
