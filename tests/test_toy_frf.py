"""Invariants of pi5rc_Benchmark.toy_frf, the variant toy generator of protocol v18 E9 level T."""

import numpy as np
import pytest

from pi5rc.forecast import make_parameters
from pi5rc.load_solve import conditioned_load
from pi5rc.step import mass_step
from pi5rc_Benchmark.toy_frf import (FIT, KINDS, TEST, VALIDATION, WARM, _RC, __provenance__, _rc_response, _step_hour,
                                     toy_world)

KEYS = {"weather", "load", "hours", "schedule", "weekday", "tau", "d", "g", "active_fraction", "kind"}

# Computed with the prototype scripts/run_frf_identification.py::toy_world(93000, kind) of the paper workspace.
PROTOTYPE = {
    "always": {"active_fraction": 0.9775390625, "load_sum": 24770.71368629878,
               "load_pick": (3.9270235120295016, 3.060365966753192, 2.302486454580041), "schedule_sum": 6144.0},
    "scheduled": {"active_fraction": 0.9972826086956522, "load_sum": 13377.485557310447,
                  "load_pick": (0.3388981982648663, 0.1840064566775828, 0.1784049952619591), "schedule_sum": 2208.0},
    "null": {"active_fraction": 1.0, "load_sum": 4355.639239630588,
             "load_pick": (0.3071131892939918, 0.2941481755914569, 0.3067611917791166), "schedule_sum": 2208.0},
}
TRUTH = {"tau": 12.714477497658383, "d": 0.5118223177511538, "g": 0.19030349075446493, "weather_sum": 170868.28547811136}


def test_toy_world_interface():
    assert (WARM, FIT, TEST, VALIDATION) == (168, 4824, 1152, 576)
    assert KINDS == ("always", "scheduled", "null")
    world = toy_world(93001, "scheduled")
    assert set(world) == KEYS and world["kind"] == "scheduled"
    n = WARM + FIT + TEST
    for key in ("weather", "load", "hours", "schedule", "weekday"):
        assert isinstance(world[key], np.ndarray) and world[key].shape == (n,)
    with pytest.raises(ValueError):
        toy_world(93001, "sometimes")


@pytest.mark.parametrize("kind", ["always", "scheduled", "null"])
def test_toy_world_matches_prototype(kind):
    world = toy_world(93000, kind)
    ref = PROTOTYPE[kind]
    assert world["tau"] == pytest.approx(TRUTH["tau"], rel=1e-12)
    assert (world["d"], world["g"]) == pytest.approx((TRUTH["d"], TRUTH["g"]), rel=1e-12)
    assert float(world["weather"].sum()) == pytest.approx(TRUTH["weather_sum"], rel=1e-14)
    assert world["active_fraction"] == ref["active_fraction"]
    assert float(world["load"].sum()) == pytest.approx(ref["load_sum"], rel=1e-12)
    assert tuple(world["load"][[0, 100, 6143]]) == pytest.approx(ref["load_pick"], rel=1e-12)
    assert float(world["schedule"].sum()) == ref["schedule_sum"]


def test_toy_truth_in_declared_range():
    """The true conditioned time constant is drawn log-uniformly in 4-200 h, and the world is deterministic by seed."""
    for seed in range(93000, 93006):
        world = toy_world(seed, "always")
        assert 4.0 <= world["tau"] <= 200.0
        assert 0 < world["d"] and 0 < world["g"]
    a, b = toy_world(93002, "null"), toy_world(93002, "null")
    np.testing.assert_array_equal(a["load"], b["load"])


def test_toy_step_shares_package_mass_dynamics():
    """The private hourly step (ported from scripts/rff_5r1c_dev.py) advances the mass exactly like the package's
    conditioned step, but integrates the energy over the hour instead of using the start-of-hour load, so the
    package's step is not numerically equivalent and is not used for the toy."""
    rc = _RC(ventilation=1.2, air_surface=3.0, surface_mass=3.0, window=.5, envelope_mass=1.0, capacity=20.0, cop=3.0)
    p = make_parameters((1.0, 3.0, 3.0, .5, 1.2, 20.0, 0.0))
    mass_toy, energy_toy = _step_hour(rc, 30.0, outdoor=35.0, setpoint=23.0, enabled=True, mass_gain=1.0)
    mass_pkg = mass_step(p, 30.0, 35.0, 23.0, 0.0, 1.0, conditioned=True, dt=1.0)
    energy_pkg = -conditioned_load(p, 35.0, 30.0, 23.0, 0.0) / 3.0
    assert mass_toy == pytest.approx(float(mass_pkg), rel=1e-12)
    assert abs(energy_toy - energy_pkg) > 1e-3
    rho, d, g = _rc_response(rc, setpoint=23.0, outdoor=40.0, mass=40.0)
    assert 0 < rho < 1 and d > 0 and g > 0


def test_toy_frf_provenance_lists_tested_invariants():
    assert __provenance__["experiments"] == ["E9"]
    assert __provenance__["revision"] == "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md"
    tested = {name[5:] for name in globals() if name.startswith("test_")}
    assert set(__provenance__["invariants"]) <= tested
