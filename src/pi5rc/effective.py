"""Effective conductance of the identified parameters, in kW/K (the unit of the conductances).

With the mass converged and no gain, the conditioned load of the balance (`load_solve.conditioned_load`) at
setpoint T_s and outdoor temperature T_e is

    load = D T_s - a T_e - b T_m,   with   T_m = (base T_e + b T_s) / K_c     (steady state of `step.advance`)
         = G_eff (T_s - T_e),

because K_c = base + b (Eq. 6). Hence G_eff = a + b base / (b + base), with a, b, D = a + b from
`load_solve.coefficients` and base = H_em + H_w H_ms / S from `step.driving_terms`.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance", "Hourly discretization"],
    "equations": ["4", "5", "6", "9"],
    "invariants": ["effective_conductance_steady_load"],
}

from .forecast import make_parameters
from .load_solve import coefficients
from .loss_prior import time_constant  # tau = C_m / K_c in hours (re-exported)
from .parameters import Parameters
from .star_node import surface_sum


def effective_conductance(p):
    """G_eff in kW/K: the steady conditioned load per kelvin of (setpoint - outdoor) once the mass has converged.

    `p` is a `Parameters` or the seven values in NAMES order."""
    if not isinstance(p, Parameters):
        p = make_parameters(p)
    a, b, _ = coefficients(p)
    base = p.h_em + p.h_w * p.h_ms / surface_sum(p)
    return a + b * base / (b + base) if b + base > 0 else a


__all__ = ["effective_conductance", "time_constant"]
