"""Independent-state physical residual, Eq. (16)."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["16"],
    "invariants": ["physics_residual"],
}

import numpy as np

from .step import advance


def physics_residual(states, k, driving, dt, capacity):
    states = np.asarray(states, dtype=float)
    driving = np.asarray(driving, dtype=float)
    if (
        states.ndim not in (1, 2)
        or states.shape[-1] < 2
        or states[..., 1:].shape != driving.shape
    ):
        raise ValueError(
            "States must be (..., N+1) and driving (..., N), without broadcasting"
        )
    return states[..., 1:] - advance(states[..., :-1], k, driving, dt, capacity)


def physics_loss(states, k, driving, dt, capacity):
    residual = physics_residual(states, k, driving, dt, capacity)
    return float(np.sum(residual**2) / residual.shape[-1])
