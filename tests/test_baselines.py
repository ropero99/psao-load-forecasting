"""Baselines: shapes, determinism, the declared information they use and the absence of leakage."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from pi5rc_Benchmark.baselines import (
    anchors,
    fit_predict_dlinear,
    fit_predict_lightgbm,
    persistence,
)

N = 24 * 60
BLOCKS = {"train": slice(0, 24 * 40), "validation": slice(24 * 40, 24 * 50), "test": slice(24 * 50, 24 * 60)}
ORIGINS = [24 * 50 + 24 * i for i in range(9)]


def world(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    series = 10 + 4 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.2, N)
    outdoor = 25 + 3 * np.sin(2 * np.pi * (t - 8) / 24)
    stamps = np.datetime64("2025-01-01T00", "h") + t
    return series, outdoor, stamps


def test_anchor_structure_for_the_two_modes():
    a1, h1 = anchors(np.array([500]), "one_step")
    assert a1[0, 0] == 499 and a1[0, -1] == 522 and set(h1[0]) == {1}
    a2, h2 = anchors(np.array([500]), "day_ahead")
    assert set(a2[0]) == {499} and h2[0].tolist() == list(range(1, 25))
    with pytest.raises(ValueError):
        persistence(np.zeros(10), [5], "bogus")


def test_persistence_is_previous_hour_and_previous_day():
    s, _, _ = world()
    one = persistence(s, ORIGINS, "one_step")
    day = persistence(s, ORIGINS, "day_ahead")
    assert one.shape == day.shape == (9, 24)
    assert one[0, 0] == s[ORIGINS[0] - 1] and one[0, 5] == s[ORIGINS[0] + 4]
    assert day[0, 3] == s[ORIGINS[0] - 24 + 3]


def test_lightgbm_shapes_determinism_and_no_leakage_after_the_origin():
    s, te, stamps = world()
    a = fit_predict_lightgbm(s, te, stamps, BLOCKS, ORIGINS, "day_ahead", seed=1)
    b = fit_predict_lightgbm(s, te, stamps, BLOCKS, ORIGINS, "day_ahead", seed=1)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (9, 24) and np.all(np.isfinite(a))
    changed = s.copy()
    changed[ORIGINS[3] :] += 100.0  # consumption from the fourth origin on must not move forecasts before it
    c = fit_predict_lightgbm(changed, te, stamps, BLOCKS, ORIGINS[:3], "day_ahead", seed=1)
    np.testing.assert_allclose(c, a[:3], atol=1e-9)
    one = fit_predict_lightgbm(s, te, stamps, BLOCKS, ORIGINS, "one_step", seed=1)
    assert one.shape == (9, 24)
    assert np.mean(np.abs(one - s[ORIGINS[0] : ORIGINS[0] + 1])) < 10


def test_dlinear_shapes_determinism_and_learns_a_periodic_series():
    s, _, _ = world()
    p = {"epochs": 8}
    a = fit_predict_dlinear(s, BLOCKS, ORIGINS, "day_ahead", seed=2, params=p)
    b = fit_predict_dlinear(s, BLOCKS, ORIGINS, "day_ahead", seed=2, params=p)
    np.testing.assert_array_equal(a, b)
    truth = np.stack([s[o : o + 24] for o in ORIGINS])
    assert a.shape == (9, 24)
    assert np.sqrt(np.mean((a - truth) ** 2)) < 2.5
    one = fit_predict_dlinear(s, BLOCKS, ORIGINS, "one_step", seed=2, params=p)
    assert one.shape == (9, 24)
