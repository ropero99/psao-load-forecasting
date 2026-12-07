"""Invariants of the change-point energy signature, Eq. (33) of proposal r19 (pi5rc.signature)."""

from __future__ import annotations

import math

import numpy as np

from pi5rc import assimilation as asm
from pi5rc import signature as sig


def _unit(n=24 * 120, seed=0, b_heat=0.0, b_cool=0.0, t_heat=14.0, t_cool=22.0, setpoint=False):
    """A synthetic hourly group: calendar + direct weather + memory + hinges + AR(1) noise; the first 70 % trains."""
    rng = np.random.default_rng(seed)
    hour = np.arange(n)
    stamps = np.datetime64("2024-01-01T00", "h") + hour.astype("timedelta64[h]")
    outdoor = 18 + 8 * np.sin(2 * np.pi * hour / (24 * 30)) + 3 * np.cos(2 * np.pi * (hour % 24 - 15) / 24)
    m = asm.memory(outdoor, math.exp(-1 / 20.0))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 0.05)
    load = (2.0 + 0.5 * ((hour % 24 >= 8) & (hour % 24 < 18)) + 0.05 * outdoor + 0.08 * m
            + b_heat * np.maximum(0, t_heat - outdoor) + b_cool * np.maximum(0, outdoor - t_cool) + noise)
    inputs = np.column_stack((outdoor, np.full(n, 21.0) + rng.normal(0, 0.2, n))) if setpoint else outdoor
    fit_mask = np.zeros(n, bool)
    fit_mask[: int(0.7 * n)] = True
    return load, inputs, asm.calendar_design(stamps), fit_mask


# hinge_zero_inside_dead_band_linear_outside
def test_hinge_columns_are_zero_inside_the_dead_band_and_linear_outside():
    t = np.array([5.0, 12.0, 15.0, 18.0, 22.0, 25.0, 31.0, np.nan])
    heat, cool = sig.hinge_columns(t, 15.0, 22.0)
    np.testing.assert_array_equal(heat[:7], [10.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(cool[:7], [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 9.0])
    assert np.isnan(heat[7]) and np.isnan(cool[7])  # a missing temperature is never read as inside the band
    slope = np.diff(sig.hinge_columns(np.array([0.0, 1.0, 2.0]), 10.0, 20.0)[0])
    np.testing.assert_array_equal(slope, [-1.0, -1.0])


# balance_pairs_heating_not_above_cooling
def test_balance_grid_is_10_to_26_c_in_1_c_steps_with_heating_not_above_cooling():
    pairs = sig.balance_pairs()
    np.testing.assert_array_equal(sig.BALANCE_GRID, np.arange(10.0, 27.0))
    assert len(pairs) == 17 * 18 // 2
    assert all(th <= tc for th, tc in pairs)
    assert (10.0, 10.0) in pairs and (26.0, 26.0) in pairs and (11.0, 10.0) not in pairs
    assert pairs == sorted(pairs)  # grid order: ties in a selection keep the first pair


# zero_hinges_reproduce_the_e10_base
def test_signature_with_zero_hinges_reproduces_the_e10_memory_base_exactly():
    load, inputs, cal, fit_mask = _unit(setpoint=True)
    built = asm.physics_bases(load, inputs, cal, fit_mask)
    e10_base = asm.base_of(built["bases"]["memory"])
    # A dead band wider than every outdoor temperature makes both hinge columns zero, so b_h = b_c = 0.
    parts = sig.signature_components(built["fits"]["memory"], load, inputs, cal, fit_mask, -100.0, 100.0)
    assert list(parts) == list(sig.PARTS)
    np.testing.assert_array_equal(parts["heating_signature"], 0.0)
    np.testing.assert_array_equal(parts["cooling_signature"], 0.0)
    for name in ("calendar", "weather_direct", "thermal_memory"):
        np.testing.assert_allclose(parts[name], built["bases"]["memory"][name], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(asm.base_of(parts), e10_base, rtol=1e-10, atol=1e-10)
    assert sig.slopes(parts, inputs, -100.0, 100.0) == {"b_heat": None, "b_cool": None}


# hinge_acts_on_outdoor_temperature_only
def test_the_hinge_reads_the_first_input_column_only():
    load, inputs, cal, fit_mask = _unit(setpoint=True, b_heat=0.3, seed=3)
    fit = asm.physics_bases(load, inputs, cal, fit_mask)["fits"]["memory"]
    parts = sig.signature_components(fit, load, inputs, cal, fit_mask, 14.0, 22.0)
    heat, _ = sig.hinge_columns(inputs[:, 0], 14.0, 22.0)
    active = heat > 0
    ratio = parts["heating_signature"][active] / heat[active]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)


def test_signature_recovers_the_declared_hinge_slopes():
    load, inputs, cal, fit_mask = _unit(b_heat=0.4, b_cool=0.25, seed=1)
    fit = asm.physics_bases(load, inputs, cal, fit_mask)["fits"]["memory"]
    parts = sig.signature_components(fit, load, inputs, cal, fit_mask, 14.0, 22.0)
    b = sig.slopes(parts, inputs, 14.0, 22.0)
    assert abs(b["b_heat"] - 0.4) < 0.1 and abs(b["b_cool"] - 0.25) < 0.1


# additive_decomposition_exact
def test_the_signature_forecast_is_the_exact_sum_of_its_parts_and_the_assimilated_correction():
    load, inputs, cal, fit_mask = _unit(b_heat=0.4, seed=2)
    fit = asm.physics_bases(load, inputs, cal, fit_mask)["fits"]["memory"]
    parts = sig.signature_components(fit, load, inputs, cal, fit_mask, 14.0, 22.0)
    base = asm.base_of(parts)
    np.testing.assert_array_equal(base, parts["calendar"] + parts["weather_direct"] + parts["thermal_memory"]
                                  + parts["heating_signature"] + parts["cooling_signature"])
    phi = asm.ar_fit(load - base, fit_mask, asm.LAGS, asm.MEAN_WINDOW)
    origins = np.arange(int(0.7 * len(load)), len(load) - 24, 24)
    out = asm.forecasts(base, load, origins, phi)
    correction = asm.forecasts(np.zeros_like(base), load - base, origins, phi)
    targets = origins[:, None] + np.arange(24)
    for mode in ("one_step", "day_ahead"):
        np.testing.assert_allclose(out[mode], base[targets] + correction[mode], rtol=1e-12, atol=1e-12)
