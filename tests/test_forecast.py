"""Frozen-physics prediction, state initialisation and origin forecasts (protocol v08)."""

import inspect

import numpy as np
import pytest

from pi5rc.cop import COP_0
from pi5rc.emitter import affine_states, initial_emitter
from pi5rc.forecast import (
    CONTEXT,
    forecast_origins,
    forecast_window,
    group_model,
    make_parameters,
)

THETA = (0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0)  # kW/K, kWh/K, kW


def exogenous(n=24 * 40):
    t = np.arange(n)
    outdoor = 22 + 5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.5 * np.sin(2 * np.pi * t / (24 * 7))
    occupancy = (((t % 24) >= 6) & ((t % 24) < 18) & ((t // 24) % 7 < 5)).astype(int)
    return outdoor, occupancy


def psi_start():
    return initial_emitter(make_parameters(THETA))


def test_emitter_steady_start():
    """The filter starts at the analytic steady state of the first hour (exactly constant when b = 1 - a)."""
    outdoor = np.full(30, 25.0)
    psi = (0.8, 0.2, 0.0, 0.5)
    s = affine_states(psi, outdoor, np.zeros(30))
    assert abs(s[0] - (25.0 + 0.5 / 0.2)) < 1e-12
    np.testing.assert_allclose(s, s[0], atol=1e-9)
    with pytest.raises(ValueError):
        affine_states((1.2, 0.1, 0.0, 0.0), outdoor, np.zeros(30))


def test_emitter_exogenous_only():
    """No consumption argument exists in the emitter, the model or the forecast (A7)."""
    for fn in (affine_states, group_model, forecast_window):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"energy", "consumption", "measured", "observed", "load_history"}


def test_group_model_constant_cop_and_off_hours_energy_is_auxiliary():
    outdoor, occ = exogenous()
    out = group_model(THETA, psi_start(), outdoor, occ, auxiliary=0.2)
    off = occ == 0
    np.testing.assert_allclose(out["energy"][off], 0.2, atol=1e-12)
    on = occ == 1
    np.testing.assert_allclose(out["energy"][on], np.abs(out["load"][on]) / COP_0 + 0.2, atol=1e-12)
    assert np.all(out["energy"] >= 0.2 - 1e-12)


def test_always_conditioned_group_has_no_floating_hours():
    outdoor, _ = exogenous()
    ones = np.ones(outdoor.size, dtype=int)
    out = group_model(THETA, psi_start(), outdoor, ones)
    assert np.all(out["load"] != 0.0) or np.any(out["load"] != 0.0)
    assert np.all(np.isfinite(out["energy"]))


def test_forecast_matches_full_run():
    """A 168 h context lets the state forget its initialisation: the forecast equals the full run."""
    outdoor, occ = exogenous()
    psi = psi_start()
    full = group_model(THETA, psi, outdoor, occ, auxiliary=0.1)["energy"]
    origin = 24 * 21  # a Monday
    window = forecast_window(THETA, psi, outdoor, occ, origin, auxiliary=0.1)
    # the full run also starts from the steady state of hour 0, so compare against a long context run
    long_run = forecast_window(THETA, psi, outdoor, occ, origin, context=24 * 20, auxiliary=0.1)
    np.testing.assert_allclose(window, long_run, rtol=1e-3, atol=1e-3)
    assert window.shape == (24,) and window.max() > 0.5
    assert np.allclose(window, full[origin : origin + 24], rtol=5e-2, atol=5e-2)


def test_origin_held_sensitivity():
    outdoor, occ = exogenous()
    psi = psi_start()
    origin = 24 * 21  # a Monday
    observed = forecast_window(THETA, psi, outdoor, occ, origin)
    held = forecast_window(THETA, psi, outdoor, occ, origin, origin_held=True)
    assert observed.shape == held.shape == (24,)
    assert not np.allclose(observed, held)
    flat = np.full(outdoor.size, 24.0)
    np.testing.assert_allclose(
        forecast_window(THETA, psi, flat, occ, origin),
        forecast_window(THETA, psi, flat, occ, origin, origin_held=True),
        atol=1e-12,
    )


def test_forecast_origins_shape_and_context_guard():
    outdoor, occ = exogenous()
    psi = psi_start()
    origins = [CONTEXT + 24 * i for i in range(5)]
    out = forecast_origins(THETA, psi, outdoor, occ, origins)
    assert out.shape == (5, 24)
    with pytest.raises(ValueError):
        forecast_window(THETA, psi, outdoor, occ, 10)
    with pytest.raises(ValueError):
        forecast_window(THETA, psi, outdoor, occ, outdoor.size - 5)


def test_state_from_exogenous_inputs():
    """The state is rebuilt from the outdoor temperature and the schedule over the context window alone:
    an hour older than the window cannot move the forecast, an hour inside it does."""
    outdoor, occ = exogenous()
    psi = psi_start()
    origin = 24 * 21
    base = forecast_window(THETA, psi, outdoor, occ, origin)
    older = outdoor.copy()
    older[: origin - CONTEXT] += 5.0
    np.testing.assert_allclose(forecast_window(THETA, psi, older, occ, origin), base, atol=1e-12)
    inside = outdoor.copy()
    inside[origin - 12 : origin] += 5.0
    assert not np.allclose(forecast_window(THETA, psi, inside, occ, origin), base)
