"""Invariants of pi5rc.frequency_reading, (Ec. 28)-(Ec. 29) of r18: coherence, frequency fit and reading rule.

The exact fixture is the package's own conditioned hourly map, whose response is (Ec. 26) of pi5rc.transfer.
"""

import functools
import math

import numpy as np
import pytest

from pi5rc.cop import COP_0
from pi5rc.forecast import make_parameters
from pi5rc.frequency_reading import (BANDS, LINEAR_THRESHOLD, MAX_RATIO, NULL_THRESHOLD, TAU_GRID, __provenance__,
                                     coherence_by_band, exogenous_prediction, fit_frequency, fit_joint, fit_time,
                                     fit_two_pole, highpass, linear_threshold, memory, multiple_coherence,
                                     partial_coherence, phase_randomized, reading_decision, reading_rule, segments,
                                     selected_bins, surrogate_threshold)
from pi5rc.load_solve import conditioned_load
from pi5rc.step import mass_step
from pi5rc.transfer import transfer

VALUES = (0.7, 2.1, 1.8, 0.4, 0.3, 30.0, 3.0)  # tau = C_m / K_c ~ 17 h


@functools.lru_cache(maxsize=None)
def conditioned_world(hours=2400, seed=3):
    """Hot weather keeps every hour conditioned, so the package's hourly map is exactly (Ec. 26)."""
    rng = np.random.default_rng(seed)
    days = np.repeat(rng.normal(0, 1.5, hours // 24 + 1), 24)[:hours]
    weather = 31 + 2 * np.cos(2 * np.pi * (np.arange(hours) - 15) / 24) + days + rng.normal(0, .5, hours)
    p = make_parameters(VALUES)
    mass, load = 29.0, np.empty(hours)
    for k, te in enumerate(weather):
        load[k] = conditioned_load(p, te, mass, 23.0, 0.4)
        mass = mass_step(p, mass, te, 23.0, 0.4, 0.6, conditioned=True, dt=1.0)
    assert load.max() < 0, "fixture must stay in the cooling sign"
    return weather, -load / COP_0, transfer(p)


def assert_recovered(fit, truth, tol=1e-3):
    assert abs(math.log(fit["tau"] / truth["tau"])) < tol
    assert fit["d"][0] == pytest.approx(truth["a0"], rel=tol)
    assert fit["g"][0] == pytest.approx(truth["a1"], rel=tol)


def test_memory_recursion():
    u = np.random.default_rng(1).normal(size=(50, 2))
    rho, state, expected = .9, u[0].copy(), []
    for row in u:
        expected.append(state.copy())
        state = rho * state + (1 - rho) * row
    np.testing.assert_allclose(memory(u, rho), expected, atol=1e-10)
    np.testing.assert_allclose(memory(u[:, 0], rho, start=2.0)[0], 2.0)


def test_daily_harmonics_excluded():
    bins = selected_bins(336, upper_period=6, exclude_period=24, width=1)
    for harmonic in (14, 28, 42):
        assert not {harmonic - 1, harmonic, harmonic + 1} & set(bins.tolist())
    assert 1 in bins and bins.max() == 54  # bin 56 (6 h) is the fourth daily harmonic
    declared = selected_bins(672, 12.0)
    assert np.all(672 / declared >= 12.0) and not {27, 28, 29, 55, 56} & set(declared.tolist())
    assert len(declared) == 51


def test_segments_lie_inside_valid_runs():
    valid = np.ones(1000, bool)
    valid[300:310] = False
    starts = segments(valid, 100)
    assert all(not (s < 310 and s + 100 > 300) for s in starts)
    assert len(segments(valid, 100, overlap=.5)) > len(starts)


def test_exact_frequency_recovery():
    """(Ec. 26) fitted on the DFT of non-overlapping segments with one transient per segment returns the package's
    a0, a1 and tau although each segment starts from an unknown state."""
    weather, load, truth = conditioned_world()
    fit = fit_frequency(load, weather, np.ones(len(load), bool), L=336)
    assert_recovered(fit, truth)
    assert fit["ci"][0] * (1 - 1e-9) <= truth["tau"] <= fit["ci"][1] * (1 + 1e-9)  # noiseless: a point interval
    assert fit["dc_gain"][0] == pytest.approx(truth["G"], rel=1e-3)
    assert fit["direct_share"][0] == pytest.approx(truth["chi"], rel=1e-3)


def test_exact_time_and_joint_recovery():
    weather, load, truth = conditioned_world()
    valid = np.ones(len(load), bool)
    assert_recovered(fit_time(load, weather, valid), truth)
    assert_recovered(fit_joint(load, weather, valid, L=336, lam=1.0), truth)


def test_coherence_separates_response_from_noise():
    """(Ec. 28): a noiseless linear response is coherent; noise independent of the input is not."""
    weather, load, _ = conditioned_world(hours=4824)
    valid = np.ones(len(load), bool)
    bins = selected_bins(336)
    coherent, _ = multiple_coherence(load, weather, valid, 336, bins)
    assert coherent.mean() > .99
    noise = np.random.default_rng(9).normal(size=len(load))
    incoherent, count = multiple_coherence(noise, weather, valid, 336, bins)
    assert count >= 20 and incoherent.mean() < .15
    ramp = load + np.linspace(0, 50, len(load))
    linear, _ = multiple_coherence(ramp, weather, valid, 336, bins, detrend="linear")
    assert linear.mean() > .99
    assert multiple_coherence(load[:400], weather[:400], valid[:400], 336, bins)[0] is None


def test_surrogate_threshold_bounds_null():
    """The phase-randomized null keeps each input's spectrum, bounds the coherence of independent noise and stays
    below that of a real response."""
    weather, load, _ = conditioned_world()
    load = load + np.random.default_rng(4).normal(0, .05, len(load))
    valid = np.ones(len(load), bool)
    bins = selected_bins(336)
    shuffled = phase_randomized(weather, valid, np.random.default_rng(0))
    np.testing.assert_allclose(np.abs(np.fft.rfft(shuffled[:, 0])), np.abs(np.fft.rfft(weather)), rtol=1e-8, atol=1e-8)
    threshold = surrogate_threshold(load, weather, valid, 336, bins, n=60, seed=1)
    noise = np.random.default_rng(2).normal(size=len(load))
    assert threshold > multiple_coherence(noise, weather, valid, 336, bins)[0].mean() * .5
    assert threshold < multiple_coherence(load, weather, valid, 336, bins)[0].mean()
    assert threshold < .5


def test_partial_coherence_removes_conditioning():
    """A load driven only by the conditioning input has no partial coherence with an independent input."""
    rng = np.random.default_rng(6)
    n = 4032
    calendar, weather = rng.normal(size=n), rng.normal(size=n)
    y = 2 * calendar + .05 * rng.normal(size=n)
    valid = np.ones(n, bool)
    bins = selected_bins(336)
    partial, _ = partial_coherence(y, weather, calendar, valid, 336, bins)
    assert partial.mean() < .15
    driven, _ = partial_coherence(y + 3 * weather, weather, calendar, valid, 336, bins)
    assert driven.mean() > .9


def test_highpass_removes_slow_drift():
    n = 3000
    x = 5 + 0.01 * np.arange(n)
    valid = np.ones(n, bool)
    filtered, kept = highpass(x, valid, window=672)
    assert kept.sum() == n - 672 and not kept[:336].any() and not kept[-336:].any()
    np.testing.assert_allclose(filtered[kept], 0.0, atol=1e-9)
    assert np.isnan(filtered[~kept]).all()


def test_two_pole_recovery():
    rng = np.random.default_rng(5)
    grid = np.geomspace(1, 2000, 34)
    fast, slow = grid[9], grid[24]
    days = np.repeat(rng.normal(0, 2, 200), 24)
    u = days + np.convolve(rng.normal(size=4800), np.ones(6) / 6, mode="same")
    y = (.2 * u + .5 * memory(u, math.exp(-1 / fast), start=3.0) + .3 * memory(u, math.exp(-1 / slow), start=-2.0) + 7)
    valid = np.ones(len(y), bool)
    for domain in ("time", "frequency"):
        fit = fit_two_pole(y, u, valid, domain=domain, L=672, taus=grid)
        assert fit["tau_fast"] == pytest.approx(fast, abs=1e-6)
        assert fit["tau_slow"] == pytest.approx(slow, abs=1e-6)
        assert fit["dc_gain"][0] == pytest.approx(1.0, abs=1e-6)
        assert fit["slow_share"] == pytest.approx(.3, abs=1e-6)
        assert fit["slow_ci"][0] <= slow <= fit["slow_ci"][1]


def test_linearity_threshold_balanced_accuracy():
    assert linear_threshold([.8, .9, .7], [.1, .2, .15]) == pytest.approx((.2 + .7) / 2)
    # ties in balanced accuracy go to the higher, more conservative threshold
    assert linear_threshold([.8, .3, .9], [.1, .2, .4]) == pytest.approx((.4 + .8) / 2)


def test_reading_rule_ec29():
    """(Ec. 29): read only when the coherence reaches max(null, linearity) and the profile interval is inside the
    searched range and spans at most a factor of four; the declared constants are the calibrated ones."""
    assert NULL_THRESHOLD == pytest.approx(0.0858, abs=5e-5) and LINEAR_THRESHOLD == pytest.approx(0.448, abs=5e-4)
    assert MAX_RATIO == 4.0
    assert len(TAU_GRID) == 121 and TAU_GRID[0] == pytest.approx(0.5) and TAU_GRID[-1] == pytest.approx(2000.0)
    fit = {"coherence": .6, "ci": (10.0, 30.0), "ci_at_edge": False}
    assert reading_decision(fit, threshold=.3, max_ratio=4)
    assert not reading_decision({**fit, "coherence": .2}, threshold=.3, max_ratio=4)
    assert not reading_decision({**fit, "ci": (5.0, 30.0)}, threshold=.3, max_ratio=4)
    assert not reading_decision({**fit, "ci_at_edge": True}, threshold=.3, max_ratio=4)
    assert not reading_decision(None, threshold=.3, max_ratio=4)
    assert reading_rule(fit, null_threshold=.3)  # .6 >= max(.3, .448)
    assert not reading_rule({**fit, "coherence": .4}, null_threshold=.3)  # below the linearity threshold
    assert not reading_rule({**fit, "coherence": .5}, null_threshold=.55)  # below the record's own null
    assert reading_rule({**fit, "ci": (10.0, 40.0)}, null_threshold=.1)
    assert not reading_rule({**fit, "ci": (10.0, 40.1)}, null_threshold=.1)


def test_prior_pulls_uninformed_tau():
    rng = np.random.default_rng(4)
    weather, load = rng.normal(size=2400), rng.normal(size=2400)
    fit = fit_time(load, weather, np.ones(2400, bool), prior=(4.5, .5))
    assert abs(math.log(fit["tau"] / 4.5)) < 1.0


def test_exogenous_prediction_reproduces_noiseless_response():
    weather, load, truth = conditioned_world()
    n = len(load)
    fit = {"rho": truth["rho_c"], "d": [truth["a0"]], "g": [truth["a1"]]}
    train = (np.arange(n) >= 400) & (np.arange(n) < n // 2)  # after the start-up transient of the memory
    prediction = exogenous_prediction(fit, load, weather, np.ones(n, bool), train)
    np.testing.assert_allclose(prediction[400:], load[400:], atol=1e-6)


def test_coherence_by_band_reports_the_declared_bands():
    weather, load, _ = conditioned_world(hours=4824)
    bands = coherence_by_band(load, weather, np.ones(len(load), bool), 672)
    assert list(bands) == [name for name, _, _ in BANDS] == ["12-24 h", "1-3 d", "3-7 d", "7-28 d"]
    assert all(value > .99 for value in bands.values())


def test_port_matches_the_prototype_numerics():
    """Faithful port of scripts/frf_dev.py: values computed with the prototype on toy world 93000 (always)."""
    from pi5rc_Benchmark.toy_frf import WARM, FIT, toy_world

    world = toy_world(93000, "always")
    mask = np.zeros(len(world["load"]), bool)
    mask[WARM:WARM + FIT] = True
    fit = fit_frequency(world["load"], world["weather"], mask, L=672, upper_period=12.0)
    assert fit["tau"] == pytest.approx(14.36564087388055, rel=1e-9)
    assert fit["ci"] == pytest.approx((12.015993028207307, 16.976396132991518), rel=1e-9)
    assert fit["coherence"] == pytest.approx(0.8604682947671777, rel=1e-9)
    assert fit["d"][0] == pytest.approx(0.49572854910695135, rel=1e-8)
    assert fit["g"][0] == pytest.approx(0.19415933057265589, rel=1e-8)
    assert (fit["segments"], fit["bins"], fit["ci_at_edge"]) == (7, 51, False)
    bins = selected_bins(672, 12.0)
    assert surrogate_threshold(world["load"], world["weather"], mask, 672, bins, n=20, seed=93000) == pytest.approx(
        0.1423431004606258, rel=1e-9)
    two = fit_two_pole(world["load"], world["weather"], mask, domain="frequency", L=672, upper_period=12.0)
    assert (two["tau_fast"], two["tau_slow"]) == pytest.approx((12.599210498948734, 19.97127334530273), rel=1e-9)
    assert two["slow_ci"] == pytest.approx((12.599210498948734, 50.17999385865613), rel=1e-9)
    assert two["slow_share"] == pytest.approx(0.048612047222673836, rel=1e-7)


def test_frequency_reading_provenance_lists_tested_invariants():
    assert __provenance__["equations"] == ["28", "29"]
    names = set(__provenance__["invariants"])
    tested = {name[5:] for name in globals() if name.startswith("test_")}
    assert names <= tested
