"""Variant toy generator of protocol v18 E9 level T: seeded conditioned 5R1C worlds of three kinds.

Port of `toy_world(seed, kind)` of the paper workspace's `scripts/run_frf_identification.py` (design in
odd/tasks/frf-coherence-identification.md, task log L2), numerics unchanged: 168 h of warm-up, 4824 h of identification
and 1152 h of test; kinds 'always' (every hour conditioned, like S and L), 'scheduled' (a weekday window with daily
edge shifts, like A and C) and 'null' (a load that does not depend on the outdoor temperature). Every world carries
unobserved diurnal internal gains, a non-thermal equipment load and 3 per cent meter noise; its true conditioned time
constant is log-uniform in 4-200 h.

The hourly step is a private port of `scripts/rff_5r1c_dev.py::step_hour`, not the package's `pi5rc.step`: both
advance the mass identically under conditioning, but `step_hour` integrates the load over the hour and handles the
switch between branches inside it, while the package's map uses the start-of-hour load (Eq. 4) and switches only at
hour boundaries. They are not numerically equivalent, so the declared generator keeps its own step.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md",
    "sections": ["E9"],
    "experiments": ["E9"],
    "invariants": ["toy_world_interface", "toy_world_matches_prototype", "toy_truth_in_declared_range",
                   "toy_step_shares_package_mass_dynamics"],
}

import math
from dataclasses import dataclass
from math import expm1, isfinite, log

import numpy as np

WARM, FIT, TEST = 168, 4824, 1152
VALIDATION = 576  # the last 576 h of the identification block
KINDS = ("always", "scheduled", "null")


@dataclass(frozen=True)
class _RC:
    ventilation: float = 1.0
    air_surface: float = 1.0
    surface_mass: float = 1.0
    window: float = 1.0
    envelope_mass: float = 1.0
    capacity: float = 1.0
    cop: float = 3.0

    def __post_init__(self):
        if any(not isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("RC parameters must be finite and positive")


def _step_hour(rc, mass, *, outdoor, setpoint, enabled, air_gain=0.0, surface_gain=0.0, mass_gain=0.0):
    """Return final mass temperature (deg C) and electric energy (kWh) of one hour."""
    if not all(isfinite(x) for x in (mass, outdoor, setpoint, air_gain, surface_gain, mass_gain)):
        raise ValueError("hourly forcings and state must be finite")
    hv, hi, hm, hw, he = (rc.ventilation, rc.air_surface, rc.surface_mass, rc.window, rc.envelope_mass)
    surface_sum = hi + hm + hw
    surface_offset = (hw * outdoor + surface_gain) / surface_sum
    surface_slope = hm / surface_sum
    surface_from_air = hi / surface_sum
    air_balance = hv + hi * (hm + hw) / surface_sum
    air_offset = (hv * outdoor + air_gain + hi * surface_offset) / air_balance
    air_slope = hi * surface_slope / air_balance
    threshold = (setpoint - air_offset) / air_slope
    cooling_slope = hi * surface_slope

    def dynamics(active):
        offset = surface_offset + surface_from_air * (setpoint if active else air_offset)
        slope = surface_slope + (0 if active else surface_from_air * air_slope)
        conductance = hm * (1 - slope) + he
        return conductance / rc.capacity, (hm * offset + he * outdoor + mass_gain) / conductance

    def segment(initial, hours, active):
        rate, equilibrium = dynamics(active)
        delta = expm1(-rate * hours)
        final = initial + (equilibrium - initial) * -delta
        if not active:
            return final, 0.0
        integral = (equilibrium - threshold) * hours - (initial - equilibrium) * delta / rate
        return final, max(0.0, cooling_slope * integral / rc.cop)

    if not enabled:
        return segment(mass, 1.0, False)
    active = mass > threshold or (mass == threshold and dynamics(False)[1] > threshold)
    end, energy = segment(mass, 1.0, active)
    if (active and end < threshold) or (not active and end > threshold):
        rate, equilibrium = dynamics(active)
        crossing = -log((threshold - equilibrium) / (mass - equilibrium)) / rate
        _, before = segment(mass, crossing, active)
        end, after = segment(threshold, 1.0 - crossing, not active)
        return end, before + after
    return end, energy


def _rc_response(rc, *, setpoint, outdoor, mass, gains=0.0):
    """Exact hourly (rho, d, g) of the conditioned toy 5R1C at an operating point inside the conditioned branch."""
    def run(m, te):
        return _step_hour(rc, m, outdoor=te, setpoint=setpoint, enabled=True, mass_gain=gains)
    h = 1e-3
    (m0, e0), (m1, e1), (m2, e2) = run(mass, outdoor), run(mass + h, outdoor), run(mass, outdoor + h)
    if min(e0, e1, e2) <= 0:
        raise ValueError("operating point is not in the conditioned branch")
    rho, gain_te = (m1 - m0) / h, (m2 - m0) / h
    alpha, beta = (e1 - e0) / h, (e2 - e0) / h
    return rho, beta, alpha * gain_te / (1 - rho)


def harmonics(hours, periods=((24, 3),)):
    """Sine and cosine columns of each period's first `order` harmonics (the 24 h nuisance of the toy fits)."""
    cols = []
    for period, order in periods:
        for k in range(1, order + 1):
            angle = 2 * np.pi * k * hours / period
            cols += [np.sin(angle), np.cos(angle)]
    return np.column_stack(cols)


def toy_world(seed, kind):
    """One seeded world: weather, load, hours, schedule, weekday (arrays), the true tau, d, g, the active fraction of
    the enabled hours and the kind."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = np.random.default_rng(seed)
    n = WARM + FIT + TEST
    hour = np.arange(n)
    days = n // 24 + 2
    synoptic = np.zeros(days)
    for i in range(1, days):
        synoptic[i] = .8 * synoptic[i - 1] + rng.normal(0, 1.2)
    fast = np.zeros(n)
    for i in range(1, n):
        fast[i] = .9 * fast[i - 1] + rng.normal(0, .25)
    amplitude = 1 + .3 * np.repeat(rng.normal(size=days), 24)[:n]
    weather = (28 + 3 * amplitude * np.cos(2 * np.pi * (hour % 24 - 15) / 24)
               + np.interp(hour / 24, np.arange(days), synoptic) + fast)
    day = hour // 24
    weekday = day % 7 < 5
    shift = np.repeat(rng.integers(-2, 3, days), 24)[:n]
    local = hour % 24
    occupied = (local >= 8 + shift) & (local < 18 + shift)
    occupancy = occupied * np.repeat(rng.uniform(.5, 1.5, days), 24)[:n] * np.where(weekday, 1, .3)
    equipment = .3 + .4 * occupancy + rng.normal(0, .02, n)
    tau_true = math.exp(rng.uniform(math.log(4), math.log(200)))
    scale = np.exp(rng.normal(0, .3, 5))
    rc1 = _RC(ventilation=rng.uniform(.5, 2) * scale[0], air_surface=scale[1] * 3, surface_mass=scale[2] * 3,
              window=scale[3] * .5, envelope_mass=scale[4], capacity=1.0)
    tau1 = -1 / math.log(_rc_response(rc1, setpoint=23, outdoor=40, mass=40)[0])
    rc = _RC(**{**vars(rc1), "capacity": tau_true / tau1})
    enabled = np.ones(n, bool) if kind == "always" else ((local >= 7 + shift) & (local < 19 + shift) & weekday)
    gains = .5 + 1.5 * occupancy
    mass, thermal, active = float(weather[0]), [], []
    for out, on, gain in zip(weather, enabled, gains):
        before = mass
        mass, energy = _step_hour(rc, mass, outdoor=float(out), setpoint=23, enabled=bool(on), mass_gain=float(gain))
        thermal.append(energy)
        active.append(energy > 0)
        if kind == "null":
            mass = before
    thermal = np.array(thermal)
    if kind == "null":
        thermal = .8 * occupancy * np.repeat(rng.uniform(.6, 1.4, days), 24)[:n]
    load = thermal + equipment
    load = load + rng.normal(0, .03 * load.mean(), n)
    truth = _rc_response(rc, setpoint=23, outdoor=40, mass=40)
    return {"weather": weather, "load": load, "hours": hour, "schedule": enabled.astype(float),
            "weekday": weekday.astype(float), "tau": float(-1 / math.log(truth[0])), "d": truth[1], "g": truth[2],
            "active_fraction": float(np.mean(np.array(active)[enabled])), "kind": kind}


def split_masks(n):
    """Identification (after the warm-up) and test masks of a toy world of n hours."""
    fit = np.zeros(n, bool)
    fit[WARM:WARM + FIT] = True
    test = np.zeros(n, bool)
    test[WARM + FIT:] = True
    return fit, test
