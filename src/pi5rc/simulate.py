"""Deterministic forward balance, Eqs. (1)-(15); not an independent-state network."""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance"],
    "equations": [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "10",
        "11",
        "12",
        "13",
        "14",
        "15",
    ],
    "invariants": ["simulator_recovery", "simulator_a2_second_family"],
}

import json
from dataclasses import dataclass

import numpy as np

from .cop import electrical_power, signed_power
from .energy import hourly_energy
from .load_solve import solve
from .schedule import schedule_values
from .step import mass_step


@dataclass(frozen=True)
class Simulation:
    mass: np.ndarray
    air: np.ndarray
    load: np.ndarray
    energy: np.ndarray

    def to_bytes(self):
        return json.dumps(
            {
                key: getattr(self, key).tolist()
                for key in ("mass", "air", "load", "energy")
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()


def simulate(
    p,
    outdoor,
    occupancy,
    conditioned,
    *,
    initial_mass,
    air_fraction,
    occupied,
    setback,
    capacity,
    cop_map,
    auxiliary,
    dt,
    seed,
    noise_std,
    allow_signed_equation14=False,
):
    """Forcing is constant on each supplied interval; load uses its start state.

    The source does not choose the regime, initial state, COP, capacity,
    auxiliary power, gain split or measurement noise. All are explicit inputs.
    Signed energy is available only for algebraic tests of the literal Eq. (14),
    never labelled a nonnegative cooling-electricity prediction.
    """
    outdoor, occupancy = (
        np.asarray(outdoor, dtype=float),
        np.asarray(occupancy, dtype=float),
    )
    modes = np.asarray(conditioned)
    if (
        outdoor.ndim != 1
        or outdoor.size == 0
        or outdoor.shape != occupancy.shape
        or modes.shape != outdoor.shape
    ):
        raise ValueError(
            "Forcing and modes must be matching nonempty one-dimensional arrays"
        )
    if modes.dtype != bool:
        raise ValueError(
            "Modes must be explicit booleans, never inferred from occupancy"
        )
    if (
        not np.all(np.isfinite(outdoor))
        or not np.isfinite(initial_mass)
        or not np.isfinite(noise_std)
        or noise_std < 0
    ):
        raise ValueError(
            "Finite forcing, initial state and nonnegative noise are required"
        )
    ga, gm, setpoints = schedule_values(
        occupancy, p.kappa, air_fraction, occupied, setback
    )
    n = len(outdoor)
    mass = np.empty(n + 1)
    air, load = np.empty(n), np.empty(n)
    mass[0] = initial_mass
    for i in range(n):
        air[i], load[i] = solve(
            p,
            outdoor[i],
            mass[i],
            ga[i],
            conditioned=bool(modes[i]),
            setpoint=setpoints[i],
        )
        mass[i + 1] = mass_step(
            p,
            mass[i],
            outdoor[i],
            setpoints[i],
            ga[i],
            gm[i],
            conditioned=bool(modes[i]),
            dt=dt,
        )
    power_fn = signed_power if allow_signed_equation14 else electrical_power
    power = power_fn(load, outdoor, capacity, cop_map, auxiliary)
    energy = hourly_energy(power, dt)
    energy = energy + np.random.default_rng(seed).normal(0, noise_std, n)
    return Simulation(mass, air, load, energy)
