"""Invariants of the assimilated residual forecast, Eq. (30) of proposal r18 (pi5rc.assimilation)."""

from __future__ import annotations

import math

import numpy as np

from pi5rc import assimilation as asm


# ar_recovers_lags_and_running_mean
def test_ar_fit_recovers_a_lag_coefficient():
    rng = np.random.default_rng(5)
    e = np.zeros(20000)
    for t in range(1, len(e)):
        e[t] = 0.8 * e[t - 1] + rng.normal()
    phi = asm.ar_fit(e, np.ones(len(e), bool), (1, 2))
    assert abs(phi[0] - 0.8) < 0.03
    assert abs(phi[1]) < 0.03


def test_ar_recovers_lags_and_running_mean():
    rng = np.random.default_rng(8)
    e = np.zeros(30000)
    for t in range(24, len(e)):
        e[t] = 0.3 * e[t - 1] + 0.4 * e[t - 24:t].mean() + rng.normal()
    phi = asm.ar_fit(e, np.ones(len(e), bool), (1,), mean_window=24)
    np.testing.assert_allclose(phi, [0.3, 0.4], atol=0.03)


def test_ar_fit_skips_hours_whose_terms_are_masked():
    rng = np.random.default_rng(9)
    e = np.zeros(20000)
    for t in range(1, len(e)):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    corrupted = e.copy()
    corrupted[5000:5100] = 1e6
    mask = np.ones(len(e), bool)
    mask[5000:5100] = False
    phi = asm.ar_fit(corrupted, mask, (1,), mean_window=24)
    assert abs(phi[0] - 0.6) < 0.05


# recursion_feeds_own_forecasts
def test_forecast_propagates_the_last_observed_residual_recursively():
    base = np.full(100, 10.0)
    y = base.copy()
    y[49] = 12.0
    forecast = asm.assimilated_forecast(base, y, np.array([50]), np.array([0.5]), (1,), horizon=3)
    np.testing.assert_allclose(forecast[0], [11.0, 10.5, 10.25])


def test_recursion_feeds_own_forecasts():
    base = np.zeros(100)
    y = np.zeros(100)
    y[26:50] = 2.0
    forecast = asm.assimilated_forecast(base, y, np.array([50]), np.array([0.0, 0.5]), (1,), horizon=2, mean_window=24)
    np.testing.assert_allclose(forecast[0], [1.0, 0.5 * (23 * 2.0 + 1.0) / 24])


def test_lags_beyond_the_origin_use_observed_residuals():
    base = np.zeros(100)
    y = np.zeros(100)
    y[26] = 4.0  # observed 24 h before the first forecast hour of origin 50
    forecast = asm.assimilated_forecast(base, y, np.array([50]), np.array([0.0, 0.25]), (1, 24), horizon=2)
    np.testing.assert_allclose(forecast[0], [1.0, 0.0])


def test_one_step_mode_reads_the_load_observed_before_each_target_hour():
    base = np.zeros(400)
    y = np.arange(400, dtype=float)
    origins = np.array([200, 224])
    out = asm.forecasts(base, y, origins, np.array([1.0] + [0.0] * 5), lags=asm.LAGS, mean_window=asm.MEAN_WINDOW)
    targets = origins[:, None] + np.arange(asm.HORIZON)
    np.testing.assert_allclose(out["one_step"], y[targets - 1])
    np.testing.assert_allclose(out["day_ahead"], np.repeat(y[origins - 1][:, None], asm.HORIZON, axis=1))


# missing_history_gives_nan
def test_missing_history_gives_nan():
    base = np.zeros(100)
    y = np.zeros(100)
    y[40] = np.nan
    assert np.isnan(asm.assimilated_forecast(base, y, np.array([50]), np.array([0.5]), (10,), 2)).all()
    assert np.isnan(asm.assimilated_forecast(base, np.zeros(100), np.array([5]), np.array([0.5]), (10,), 2)).all()


# calendar_reference_cell_and_rank
def test_calendar_reference_cell_and_rank():
    stamps = np.arange(np.datetime64("2024-10-07T00", "h"), np.datetime64("2024-10-21T00", "h"))  # a Monday
    cal = asm.calendar(stamps)
    assert cal.shape == (len(stamps), 71)
    assert cal[0].sum() == 0
    assert np.all(cal.sum(axis=1) <= 1)
    saturday_ten, sunday_ten = cal[5 * 24 + 10], cal[6 * 24 + 10]
    assert saturday_ten.sum() == 1
    assert not np.array_equal(saturday_ten, sunday_ten)
    np.testing.assert_array_equal(cal[10], cal[24 + 10])
    design = asm.calendar_design(stamps)
    assert design.shape == (len(stamps), 72)
    assert np.linalg.matrix_rank(design) == 72
    scheduled = asm.calendar_design(stamps, schedule=(np.arange(len(stamps)) % 24 >= 8).astype(float))
    assert scheduled.shape == (len(stamps), 73)


# memory_fit_recovers_first_order_response
def _first_order_world(n=3000, tau=30.0, d=0.4, g=1.1, seed=3):
    rng = np.random.default_rng(seed)
    days = n // 24 + 2
    synoptic = np.zeros(days)
    for i in range(1, days):
        synoptic[i] = 0.8 * synoptic[i - 1] + rng.normal(0, 1.2)
    hour = np.arange(n)
    u = 25 + 3 * np.cos(2 * np.pi * (hour % 24 - 15) / 24) + np.interp(hour / 24, np.arange(days), synoptic)
    rho = math.exp(-1 / tau)
    m = asm.memory(u, rho)
    return u, 2.0 + d * u + g * m, rho


def test_memory_follows_the_first_order_recursion():
    u, _, rho = _first_order_world(n=200)
    m = asm.memory(u, rho)
    expected = np.empty_like(u)
    expected[0] = u[0]
    for k in range(1, len(u)):
        expected[k] = rho * expected[k - 1] + (1 - rho) * u[k - 1]
    np.testing.assert_allclose(m, expected, rtol=1e-10, atol=1e-10)


def test_memory_fit_recovers_first_order_response():
    u, y, _ = _first_order_world()
    fit = asm.fit_memory(y, u, np.ones(len(y), bool))
    assert abs(math.log(fit["tau"] / 30.0)) < 0.02
    np.testing.assert_allclose(fit["d"], [0.4], atol=1e-3)
    np.testing.assert_allclose(fit["g"], [1.1], atol=1e-3)
    synoptic = asm.fit_memory(y, u, np.ones(len(y), bool), taus=asm.SYNOPTIC_TAUS)
    assert synoptic["tau"] <= 168.0 + 1e-9


def test_physics_bases_share_the_calendar_and_memory_base_matches_the_exogenous_load():
    u, y, _ = _first_order_world(n=2400)
    stamps = np.arange(np.datetime64("2024-01-01T00", "h"), np.datetime64("2024-01-01T00", "h") + np.timedelta64(len(y), "h"))
    cal = asm.calendar_design(stamps)
    fit_mask = np.zeros(len(y), bool)
    fit_mask[:1800] = True
    out = asm.physics_bases(y, u, cal, fit_mask)
    assert set(out["bases"]) == set(asm.BASES)
    assert set(out["bases"]["memory"]) == {"calendar", "weather_direct", "thermal_memory"}
    assert set(out["bases"]["calendar"]) == {"calendar"}
    memory_base = sum(out["bases"]["memory"].values())
    np.testing.assert_allclose(memory_base[1800:], y[1800:], atol=1e-4)
