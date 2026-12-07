"""Data plus weighted physical, spectral and prior losses, Eq. (17) of r15."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss", "Spectral electrical term"],
    "equations": ["17"],
    "invariants": ["total_reduction", "total_spectral_weight"],
}


def total_loss(data, physics, prior, *, lambda_, mu, eta=0.0, spectral=0.0):
    """L = L_data + lambda L_phys + eta L_spec + mu L_prior.

    eta = 0 recovers the objective of the previous revision exactly (r15).
    """
    if min(data, physics, prior, spectral, lambda_, mu, eta) < 0:
        raise ValueError("Losses and penalty weights must be nonnegative")
    return data + lambda_ * physics + eta * spectral + mu * prior
