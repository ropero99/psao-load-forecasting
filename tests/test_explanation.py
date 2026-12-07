"""Invariants of the additive explanation of the assimilated forecast, Eq. (31) of proposal r18 (pi5rc.explanation)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc import explanation as ex


def _world(n=2600, seed=11):
    rng = np.random.default_rng(seed)
    hour = np.arange(n)
    u = 25 + 3 * np.cos(2 * np.pi * (hour % 24 - 15) / 24) + np.cumsum(rng.normal(0, 0.2, n)) * 0.1
    m = asm.memory(u, math.exp(-1 / 20.0))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.3)
    y = 3 + 0.5 * (hour % 24 >= 8) + 0.3 * u + 0.8 * m + e
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    return y, u, asm.calendar_design(stamps)


def _forecast():
    y, u, cal = _world()
    fit_mask = np.zeros(len(y), bool)
    fit_mask[:1900] = True
    parts = asm.physics_bases(y, u, cal, fit_mask)["bases"]["memory"]
    base = asm.base_of(parts)
    phi = asm.ar_fit(y - base, fit_mask, asm.LAGS, asm.MEAN_WINDOW)
    origins = 1900 + 24 * np.arange(25)
    out = asm.forecasts(base, y, origins, phi)
    return y, parts, out, origins[:, None] + np.arange(asm.HORIZON), fit_mask


# parts_add_up_to_forecast
@pytest.mark.parametrize("mode", ["one_step", "day_ahead"])
def test_parts_add_up_to_forecast(mode):
    _, parts, out, targets, _ = _forecast()
    pieces = ex.decompose(parts, out[mode], targets)
    assert tuple(pieces) == ex.PARTS
    np.testing.assert_allclose(sum(pieces.values()), out[mode], rtol=1e-12, atol=1e-12)


def test_decompose_refuses_a_forecast_that_is_not_the_base_plus_a_correction_of_the_same_shape():
    _, parts, out, targets, _ = _forecast()
    with pytest.raises(ValueError):
        ex.decompose(parts, out["day_ahead"][:, :5], targets)


# covariance_shares_sum_to_one
def test_covariance_shares_sum_to_one():
    rng = np.random.default_rng(1)
    parts = {"a": rng.normal(size=500), "b": 2 * rng.normal(size=500), "c": np.full(500, 3.0)}
    shares = ex.covariance_shares(parts)
    assert abs(sum(shares.values()) - 1.0) < 1e-12
    assert abs(shares["c"]) < 1e-12
    assert shares["b"] > shares["a"]


def test_summary_reports_every_part_and_the_measured_and_supplied_level_shifts():
    y, parts, out, targets, fit_mask = _forecast()
    summary = ex.summarize(parts, out["day_ahead"], targets, y, fit_mask)
    for key in ("mean_abs", "test_std", "covariance_share"):
        assert set(summary[key]) == set(ex.PARTS)
    assert abs(sum(summary["covariance_share"].values()) - 1.0) < 1e-9
    pieces = ex.decompose(parts, out["day_ahead"], targets)
    assert summary["test_std"]["thermal_memory"] == pytest.approx(float(np.std(pieces["thermal_memory"])))
    assert summary["mean_abs"]["calendar"] == pytest.approx(float(np.mean(np.abs(pieces["calendar"]))))
    assert set(summary["level_shift_vs_train"]) == {"calendar", "weather_direct", "thermal_memory"}
    train_mean = np.mean(parts["thermal_memory"][fit_mask])
    assert summary["level_shift_vs_train"]["thermal_memory"] == pytest.approx(
        float(np.mean(parts["thermal_memory"][targets]) - train_mean))
    assert summary["measured_level_shift_vs_train"] == pytest.approx(float(np.mean(y[targets]) - np.mean(y[fit_mask])))
