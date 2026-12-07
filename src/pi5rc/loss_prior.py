"""Prior penalty, Eq. (19): r15 writes it on dimensionless quantities (time constant, conductance shares)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["19"],
    "invariants": ["prior_standardization", "dimensionless_prior"],
}

import numpy as np

from .damping import dampings

#: Share order of the five conductances.
SHARE_NAMES = ("h_em", "h_ms", "h_is", "h_w", "h_ve")

#: Declared conventions of protocol v08 (Parameters table, 'Prior conventions'): centres and
#: log-scale widths of the prior on the time constant tau = C_m / K_c (hours) and on the shares
#: of the five conductances in their sum. The same for the four groups; ISO 13790 defaults.
PRIOR_V08 = {
    "tau": (4.5, 0.6),
    "shares": {
        "h_ms": (0.52, 0.25),
        "h_is": (0.36, 0.25),
        "h_ve": (0.06, 1.0),
        "h_em": (0.04, 1.0),
        "h_w": (0.012, 1.0),
    },
}


def prior_loss(theta, prior, sigma):
    theta, prior, sigma = (np.asarray(x, dtype=float) for x in (theta, prior, sigma))
    if theta.shape != prior.shape or theta.shape != sigma.shape or theta.size == 0:
        raise ValueError("Theta, prior and sigma must have identical nonempty shapes")
    if not all(np.all(np.isfinite(x)) for x in (theta, prior, sigma)) or np.any(
        sigma <= 0
    ):
        raise ValueError("Finite inputs and strictly positive sigma are required")
    return float(np.sum(((theta - prior) / sigma) ** 2))


def time_constant(p):
    """tau = C_m / K_c in hours, with K_c of Eq. (6); C_m in kWh/K and K in kW/K."""
    kc, _ = dampings(p)
    return p.c_m / kc


def conductance_shares(p):
    """Shares H_j / sum_i H_i of the five conductances, in SHARE_NAMES order."""
    values = np.array([getattr(p, name) for name in SHARE_NAMES], dtype=float)
    total = values.sum()
    if total <= 0:
        raise ValueError("The conductances must have a positive sum")
    return values / total


def dimensionless_prior_loss(parameters_by_group, prior=PRIOR_V08):
    """Eq. (19) of r15: sum over groups of the squared log distance of tau and of each
    conductance share to its prior centre, in units of its log-scale width."""
    if not parameters_by_group:
        raise ValueError("At least one group is required")
    tau_centre, tau_sigma = prior["tau"]
    total = 0.0
    for p in parameters_by_group:
        total += ((np.log(time_constant(p)) - np.log(tau_centre)) / tau_sigma) ** 2
        shares = dict(zip(SHARE_NAMES, conductance_shares(p)))
        for name, (centre, sigma) in prior["shares"].items():
            if shares[name] <= 0:
                raise ValueError("A share of zero has no logarithm")
            total += ((np.log(shares[name]) - np.log(centre)) / sigma) ** 2
    return float(total)
