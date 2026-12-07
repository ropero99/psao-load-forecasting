"""The affine state filter that emits the mass-temperature trajectory (Eq. 16 of r15).

r15 names the emitter of the physical residual: an affine filter of the same order as the mass
dynamics, with coefficients that differ by group and are never derived from the damping or from the
mass capacitance. It uses only the outdoor temperature and the schedule, and starts from the analytic
steady state of the first hour of the window it is run over.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["16"],
    "invariants": ["emitter_steady_start", "emitter_exogenous_only"],
}

import numpy as np

from .damping import dampings


def affine_states(psi, outdoor, occupancy):
    """T_m(k+1) = a T_m(k) + b T_e(k) + c o_k + d, from T_m(0) = T_e(0) + d / (1 - a).

    Returns n + 1 states for n hours. The coefficients psi = (a, b, c, d) need |a| < 1.
    """
    from scipy.signal import lfilter

    a, b, c, d = psi
    if not abs(a) < 1:
        raise ValueError("The emitter needs |a| < 1")
    outdoor = np.asarray(outdoor, dtype=float)
    occupancy = np.asarray(occupancy, dtype=float)
    if outdoor.shape != occupancy.shape or outdoor.ndim != 1:
        raise ValueError("Outdoor temperature and occupancy must share one hourly axis")
    initial = outdoor[0] + d / (1 - a)
    forcing = b * outdoor + c * occupancy + d
    tail, _ = lfilter([1.0], [1.0, -a], forcing, zi=[a * initial])
    return np.r_[initial, tail]


def initial_emitter(p, dt=1.0):
    """Deterministic start (a, b, c, d) from the parameters: the conditioned retention factor,
    its gain on the outdoor temperature, and zero schedule and constant terms."""
    kc, _ = dampings(p)
    a = float(np.exp(-kc * dt / p.c_m))
    return np.array([a, (1 - a) / kc, 0.0, 0.0])
