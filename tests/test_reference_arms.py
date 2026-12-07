"""M0: the reference arms of protocol v09 (profile, profile plus cubic temperature, seasonal-naive 168 h)."""

import numpy as np
import pytest

from pi5rc_Benchmark.reference_arms import (
    HORIZON,
    fit_profile,
    profile_predictions,
    seasonal_naive_predictions,
)

N = 24 * 7 * 12
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)  # a Monday
TRAIN = slice(0, 24 * 7 * 8)
HOURS = (STAMPS.astype("datetime64[h]").astype(int) % 24)
WEEKEND = ((STAMPS.astype("datetime64[D]").astype(int) + 3) % 7) >= 5  # 1970-01-01 was a Thursday
TEMP = 20 + 5 * np.sin(np.arange(N) / 17.0)


def _profile():
    return 10 + HOURS + 7 * WEEKEND


def test_the_profile_is_recovered_from_the_training_block_alone():
    series = _profile().astype(float)
    model = fit_profile(series, TEMP, STAMPS, TRAIN, cubic=False)
    origins = [24 * 7 * 9, 24 * 7 * 10 + 24]
    pred = profile_predictions(model, TEMP, STAMPS, origins)
    assert pred.shape == (2, HORIZON)
    for row, o in zip(pred, origins):
        np.testing.assert_allclose(row, series[o : o + HORIZON], atol=1e-8)


def test_the_cubic_term_recovers_a_cubic_of_temperature():
    series = _profile() + 0.01 * (TEMP - 20) ** 3 + 0.3 * (TEMP - 20)
    flat = fit_profile(series, TEMP, STAMPS, TRAIN, cubic=False)
    cubic = fit_profile(series, TEMP, STAMPS, TRAIN, cubic=True)
    o = [24 * 7 * 9]
    err_flat = np.abs(profile_predictions(flat, TEMP, STAMPS, o) - series[o[0] : o[0] + HORIZON]).max()
    err_cubic = np.abs(profile_predictions(cubic, TEMP, STAMPS, o) - series[o[0] : o[0] + HORIZON]).max()
    assert err_cubic < 1e-6 < err_flat


def test_nothing_after_the_training_block_enters_the_fit():
    series = _profile() + 0.2 * (TEMP - 20)
    other = series.copy()
    other[TRAIN.stop :] += 1000.0
    a = fit_profile(series, TEMP, STAMPS, TRAIN, cubic=True)
    b = fit_profile(other, TEMP, STAMPS, TRAIN, cubic=True)
    o = [24 * 7 * 9]
    np.testing.assert_array_equal(profile_predictions(a, TEMP, STAMPS, o), profile_predictions(b, TEMP, STAMPS, o))


def test_seasonal_naive_is_the_window_one_week_earlier():
    series = np.arange(N, dtype=float)
    origins = [24 * 7 * 9, 24 * 7 * 10]
    pred = seasonal_naive_predictions(series, origins)
    for row, o in zip(pred, origins):
        np.testing.assert_array_equal(row, series[o - 168 : o - 168 + HORIZON])


def test_a_degenerate_training_block_is_refused():
    with pytest.raises(ValueError):
        fit_profile(np.zeros(N), TEMP, STAMPS, slice(0, 10), cubic=False)
