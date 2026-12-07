"""Free head, autocorrelation, identifiability and dispersion diagnostics."""

import numpy as np
import pytest

from pi5rc_Benchmark.diagnostics import (
    acf_interval,
    cv_ratio_interval,
    dispersion,
    free_head_predictions,
    hourly_acf,
    identifiability,
)

N = 24 * 40


def test_free_head_uses_only_temperature_and_schedule_and_fits_the_training_block():
    rng = np.random.default_rng(0)
    t = np.arange(N)
    outdoor = 24 + 5 * np.sin(2 * np.pi * t / 24)
    occ = (((t % 24) >= 6) & ((t % 24) < 18)).astype(int)
    energy = occ * (2.0 + 0.8 * np.clip(outdoor - 22, 0, None)) + 0.05 + rng.normal(0, 0.05, N)
    train = slice(0, 24 * 30)
    pred = free_head_predictions(energy, outdoor, occ, train)
    assert pred.shape == (N,) and np.all(pred >= 0)
    assert np.sqrt(np.mean((pred[train] - energy[train]) ** 2)) < 0.4
    changed = energy.copy()
    changed[train.stop :] += 50
    np.testing.assert_allclose(pred, free_head_predictions(changed, outdoor, occ, train))


def test_hourly_acf_detects_a_daily_pattern_and_not_noise():
    rng = np.random.default_rng(1)
    t = np.arange(24 * 60)
    pattern = np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.1, t.size)
    noise = rng.normal(size=t.size)
    assert hourly_acf(pattern, 24) > 0.8 and abs(hourly_acf(noise, 24)) < 0.15
    lo, hi = acf_interval(noise, 24, repetitions=100, seed=2)
    assert lo < 0 < hi
    lo, hi = acf_interval(pattern, 24, repetitions=100, seed=2)
    assert lo > 0.5
    with pytest.raises(ValueError):
        hourly_acf(np.ones(50), 24)


def test_identifiability_rule_and_dispersion_helpers():
    from pi5rc.forecast import make_parameters  # noqa: F401

    ok = {"success": True, "at_bound": [], "theta": [0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0]}
    stuck = {"success": True, "at_bound": ["h_em"], "theta": [0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0]}
    failed = {"success": False, "at_bound": []}
    out = identifiability({"A": [ok, ok, stuck], "B": [stuck, failed, ok]})
    assert out["A"]["identifiable"] and not out["B"]["identifiable"]
    wide = {**ok, "theta": [0.7, 2.1, 1.8, 0.4, 0.3, 24.0, 3.0]}
    disp = dispersion({"A": [ok, wide, ok], "B": [ok]})
    assert disp["A"]["tau_cv"] > 0 and disp["B"] is None
    ratio = cv_ratio_interval([ok, wide, ok], [ok, ok, ok], repetitions=50, seed=3)
    assert ratio["ratio"] is None
    ratio = cv_ratio_interval([ok, wide, ok, wide], [ok, ok, wide, ok], repetitions=50, seed=3)
    assert ratio["ratio"] is not None and ratio["interval"] is not None
