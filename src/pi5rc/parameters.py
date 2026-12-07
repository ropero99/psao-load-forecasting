"""Immutable Eq. (20) parameters; prior bounds must be supplied, never inferred."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Physics-informed loss"],
    "equations": ["20"],
    "invariants": ["parameter_bounds"],
}

from dataclasses import dataclass, replace
from math import isfinite

NAMES = ("h_em", "h_ms", "h_is", "h_w", "h_ve", "c_m", "kappa")


@dataclass(frozen=True)
class Parameters:
    """Conductances kW/K, capacitance kWh/K, gains kW; time in hours.

    Bounds are a caller-supplied prior map in NAMES order. No numerical
    prior bounds are specified by the revision. Zero conductances are allowed
    only for decoupling limits; the evaluated dynamics still require K_f > 0.
    """

    h_em: float
    h_ms: float
    h_is: float
    h_w: float
    h_ve: float
    c_m: float
    kappa: float
    bounds: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if len(self.bounds) != len(NAMES):
            raise ValueError("Provide seven prior bounds in NAMES order")
        immutable = tuple(tuple(pair) for pair in self.bounds)
        object.__setattr__(self, "bounds", immutable)
        for name, (lo, hi) in zip(NAMES, immutable):
            value = getattr(self, name)
            if (
                not all(isfinite(x) for x in (lo, hi, value))
                or not 0 <= lo <= value <= hi
            ):
                raise ValueError(f"{name}: outside finite nonnegative prior bounds")
        if self.c_m <= 0:
            raise ValueError("C_m must be positive")

    def updated(self, **values):
        """Every update constructs and validates a new immutable vector."""
        return replace(self, **values)
