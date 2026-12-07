"""Bounded minimisation of Eqs. (17)-(20), without an invented network architecture."""

from __future__ import annotations

__provenance__ = {
    "assumptions": ["A2"],
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["17", "18", "19", "20"],
    "invariants": ["scale_invariance"],
}

import numpy as np
from scipy.optimize import least_squares

from .parameters import NAMES


def fit(
    initial,
    observed,
    model,
    *,
    free,
    fixed_scale,
    prior,
    sigma,
    lambda_,
    mu,
    max_nfev,
    tolerance,
):
    """Identify a caller-declared subset of theta with an explicitly fixed scale.

    model(parameters) returns (energy, independent_state_residual), the latter
    evaluated with Eq. (16) by the caller. A forward simulator may return zero
    residual only as a data-only identification control, not as a PINN.
    No architecture, prior, scale anchor or numerical optimiser budget is
    specified in the revision; each must be supplied. Fixed scale does NOT
    guarantee structural identifiability of all seven physical parameters.
    """
    free = tuple(free)
    if (
        not free
        or len(set(free)) != len(free)
        or any(name not in NAMES for name in free)
    ):
        raise ValueError("Free parameters must be a nonempty distinct subset of theta")
    if fixed_scale not in NAMES[:6] or fixed_scale in free:
        raise ValueError("A declared thermal scale parameter must remain fixed")
    observed = np.asarray(observed, dtype=float)
    if (
        observed.ndim not in (1, 2)
        or observed.shape[-1] == 0
        or not np.all(np.isfinite(observed))
    ):
        raise ValueError("Observed energy must have a nonempty finite time axis")
    prior, sigma = np.asarray(prior, dtype=float), np.asarray(sigma, dtype=float)
    if (
        prior.shape != (7,)
        or sigma.shape != (7,)
        or np.any(sigma <= 0)
        or not np.all(np.isfinite([prior, sigma]))
    ):
        raise ValueError(
            "Supply seven finite prior means and positive standard deviations"
        )
    if (
        min(lambda_, mu) < 0
        or not all(np.isfinite(x) for x in (lambda_, mu, tolerance))
        or tolerance <= 0
        or max_nfev <= 0
    ):
        raise ValueError("Supply valid weights, tolerance and evaluation budget")
    n = observed.shape[-1]

    def unpack(x):
        return initial.updated(**dict(zip(free, x)))

    def residual(x):
        p = unpack(x)
        predicted, physical = (np.asarray(a, dtype=float) for a in model(p))
        if (
            predicted.shape != observed.shape
            or not np.all(np.isfinite(predicted))
            or not np.all(np.isfinite(physical))
        ):
            raise ValueError(
                "Model outputs must be finite; energy must match observations"
            )
        values = np.array([getattr(p, name) for name in NAMES])
        return np.concatenate(
            (
                (predicted - observed).ravel() / np.sqrt(n),
                np.sqrt(lambda_ / n) * physical.ravel(),
                np.sqrt(mu) * (values - prior) / sigma,
            )
        )

    indices = [NAMES.index(name) for name in free]
    lo, hi = zip(*(initial.bounds[i] for i in indices))
    result = least_squares(
        residual,
        [getattr(initial, name) for name in free],
        bounds=(lo, hi),
        xtol=tolerance,
        ftol=tolerance,
        gtol=tolerance,
        max_nfev=max_nfev,
        x_scale="jac",
    )
    return unpack(result.x), result
