"""Conditioned transfer function of the hourly map and its scale-free readings, Eqs. (26)-(27).

Under conditioning, with a setpoint and gains that do not depend on the outdoor temperature and a cooling load that
keeps its sign (A14), the hourly energy of Eqs. (4), (9), (10), (14) and (15) responds to the outdoor temperature as

    H(q) = a0 + a1 (1 - rho_c) / (q - rho_c),

where a0 is the direct path through ventilation and windows and a1 the path through the mass. The coefficients are
written for the cooling sign (E = -Phi_HC dt / COP_0); in heating both change sign. This module only rewrites the
conditioned branch of the existing helpers (S of Eq. 1, A, B, D of Eq. 4-5, K_c of Eq. 6, rho of Eq. 8, the
conditioned driving term of Eq. 10); it never re-derives them.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["26", "27"],
    "invariants": ["transfer_matches_conditioned_map", "transfer_readings_follow_ec27", "a2_invariance"],
}

import math

import numpy as np

from .cop import COP_0
from .damping import dampings
from .load_solve import coefficients
from .step import driving_terms, retention


def transfer(p, cop0=COP_0, dt=1.0):
    """(Ec. 26)-(Ec. 27) of one group: a0, a1, rho_c, tau (hours), chi (direct share) and the steady gain G.

    a0 = dt / COP_0 (H_ve + H_tr,w H_tr,is / S); a1 = dt / (COP_0 K_c) (H_tr,ms H_tr,is / S)
    (H_tr,em + H_tr,w H_tr,ms / S); tau = -dt / ln rho_c = C_m / K_c; chi = a0 / (a0 + a1); G = a0 + a1.
    """
    if not np.isscalar(cop0) or not math.isfinite(cop0) or cop0 <= 0:
        raise ValueError("COP_0 must be a positive finite scalar")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("The time step must be positive and finite")
    a, b, _ = coefficients(p)
    kc, _ = dampings(p)
    # the conditioned driving term of Eq. (10) per kelvin of outdoor temperature: H_tr,em + H_tr,w H_tr,ms / S
    outdoor_drive, _ = driving_terms(p, 1.0, 0.0, 0.0, 0.0)
    rho_c = float(retention(kc, dt, p.c_m))
    a0 = dt / cop0 * a
    a1 = dt / (cop0 * kc) * b * outdoor_drive
    return {"a0": float(a0), "a1": float(a1), "rho_c": rho_c, "tau": float(-dt / math.log(rho_c)),
            "chi": float(a0 / (a0 + a1)), "G": float(a0 + a1)}


def frequency_response(tf, frequency, dt=1.0):
    """H(q) of (Ec. 26) at q = exp(i 2 pi f dt), f in cycles per hour; a scalar or an array of frequencies."""
    q = np.exp(2j * np.pi * np.asarray(frequency, dtype=float) * dt)
    value = tf["a0"] + tf["a1"] * (1 - tf["rho_c"]) / (q - tf["rho_c"])
    return complex(value) if np.ndim(value) == 0 else value
