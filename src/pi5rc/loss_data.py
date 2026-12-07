"""Squared hourly energy error, Eq. (18), divided by N, not N times groups."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["18"],
    "invariants": ["data_loss"],
}

import numpy as np


def data_loss(predicted, observed):
    predicted, observed = (
        np.asarray(predicted, dtype=float),
        np.asarray(observed, dtype=float),
    )
    if (
        predicted.shape != observed.shape
        or predicted.ndim not in (1, 2)
        or predicted.shape[-1] == 0
    ):
        raise ValueError("Matching nonempty (N,) or (groups, N) arrays are required")
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(observed)):
        raise ValueError("Data loss requires finite inputs")
    return float(np.sum((predicted - observed) ** 2) / predicted.shape[-1])
