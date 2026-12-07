"""Exact constant-forcing advance; never explicit Euler, Eqs. (8)-(11)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Hourly discretization"],
    "equations": ["8", "9", "10", "11"],
    "invariants": ["retention", "exact_step"],
}

import numpy as np

from .damping import dampings
from .load_solve import coefficients
from .star_node import surface_sum


def retention(k, dt, capacity):
    if min(k, dt, capacity) <= 0:
        raise ValueError("K, dt and C_m must be positive")
    return np.exp(-k * dt / capacity)


def advance(mass, k, driving, dt, capacity):
    rho = retention(k, dt, capacity)
    return rho * mass - np.expm1(-k * dt / capacity) * driving / k


def driving_terms(p, outdoor, setpoint, air_gain, mass_gain):
    s = surface_sum(p)
    a, b, d = coefficients(p)
    base = p.h_em + p.h_w * p.h_ms / s
    uc = base * outdoor + b * setpoint + mass_gain
    uf = (base + b * a / d) * outdoor + b * air_gain / d + mass_gain
    return uc, uf


def mass_step(p, mass, outdoor, setpoint, air_gain, mass_gain, *, conditioned, dt):
    kc, kf = dampings(p)
    uc, uf = driving_terms(p, outdoor, setpoint, air_gain, mass_gain)
    return advance(
        mass, kc if conditioned else kf, uc if conditioned else uf, dt, p.c_m
    )
