"""Effective conductance G_eff in W/K-like units (kW/K here) of the identified parameters."""

import numpy as np
import pytest

from pi5rc.effective import effective_conductance, time_constant
from pi5rc.forecast import make_parameters
from pi5rc.load_solve import coefficients
from pi5rc.loss_prior import time_constant as prior_time_constant
from pi5rc.simulate import simulate
from pi5rc.star_node import surface_sum

SETS = [
    (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 0.0),
    (0.3, 1.1, 0.8, 0.2, 0.4, 5.0, 0.0),
    (2.0, 0.5, 3.0, 1.5, 0.1, 40.0, 0.0),
]


def _steady_load(values, setpoint, te, n=24 * 60):
    """Steady conditioned load of the simulator: constant outdoor, always conditioned, no gain, converged mass."""
    p = make_parameters(values)
    sim = simulate(
        p, np.full(n, te), np.ones(n), np.ones(n, dtype=bool), initial_mass=te, air_fraction=0.5,
        occupied=setpoint, setback=setpoint, capacity=1e6, cop_map=lambda t, plr: 1.0, auxiliary=0.0,
        dt=1.0, seed=0, noise_std=0.0,
    )
    return sim.load[-1], sim.mass[-1], p


@pytest.mark.parametrize("values", SETS)
@pytest.mark.parametrize("setpoint,te", [(21.0, 5.0), (24.0, 31.0), (21.0, -3.0)])
def test_steady_load_is_geff_times_difference(values, setpoint, te):
    load, mass, p = _steady_load(values, setpoint, te)
    assert load == pytest.approx(effective_conductance(p) * (setpoint - te), rel=1e-9, abs=1e-9)


def test_formula_matches_the_symbols_of_the_balance():
    p = make_parameters(SETS[0])
    s = surface_sum(p)
    a, b, d = coefficients(p)
    base = p.h_em + p.h_w * p.h_ms / s
    assert a == pytest.approx(p.h_ve + p.h_w * p.h_is / s)
    assert effective_conductance(p) == pytest.approx(a + b * base / (b + base), rel=1e-12)


def test_between_decoupled_and_series_limits():
    p = make_parameters(SETS[0])
    a, b, _ = coefficients(p)
    assert a < effective_conductance(p) < a + b  # the mass path adds less than a short circuit would


def test_accepts_a_parameter_vector_and_time_constant_is_the_prior_one():
    p = make_parameters(SETS[1])
    assert effective_conductance(list(SETS[1])) == pytest.approx(effective_conductance(p))
    assert time_constant(p) == prior_time_constant(p)
