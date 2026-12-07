"""Secondary measures of E1, E2 and E7 (protocol v09): MAE and RMSE in kWh, per-step MAE, error growth, NRMSE by hour of day."""

from types import SimpleNamespace

import numpy as np

from pi5rc_Benchmark.secondary import secondary_measures

ORIGINS = [0, 24, 48]
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(24 * 6).astype("timedelta64[h]")


def _campaign():
    series = 10.0 + np.arange(24 * 6) % 24  # mean 21.5, a daily shape
    return SimpleNamespace(timestamps=STAMPS, groups={g: series for g in "SACL"})


def test_constant_error_gives_flat_per_step_mae_and_zero_growth():
    c = _campaign()
    meas = np.stack([c.groups["S"][o : o + 24] for o in ORIGINS])
    draws = {"arm": {g: np.stack([meas + 2.0, meas + 2.0]) for g in "SACL"}}  # two draws, error +2 kWh everywhere
    out = secondary_measures(draws, c, ORIGINS)["arm"]["S"]
    assert abs(out["mae_kwh"] - 2.0) < 1e-12 and abs(out["rmse_kwh"] - 2.0) < 1e-12
    assert np.allclose(out["per_step_mae"], 2.0) and len(out["per_step_mae"]) == 24 and abs(out["error_growth_per_step"]) < 1e-12
    assert len(out["nrmse_by_hour"]) == 24 and all(v > 0 for v in out["nrmse_by_hour"])


def test_growing_error_has_a_positive_slope_and_the_hour_axis_follows_the_clock():
    c = _campaign()
    meas = np.stack([c.groups["S"][o : o + 24] for o in ORIGINS])
    err = np.arange(24, dtype=float)[None, None, :] * 0.1
    draws = {"arm": {g: np.stack([meas + err[0]]) for g in "SACL"}}
    out = secondary_measures(draws, c, ORIGINS)["arm"]["L"]
    assert abs(out["error_growth_per_step"] - 0.1) < 1e-9
    assert out["nrmse_by_hour"][0] < out["nrmse_by_hour"][23]  # the error grows through the day-ahead window


def test_hours_where_the_measured_mean_is_zero_give_nan_not_inf():
    c = _campaign()
    zero = SimpleNamespace(timestamps=STAMPS, groups={g: np.zeros(24 * 6) for g in "SACL"})
    meas = np.zeros((3, 24))
    out = secondary_measures({"arm": {g: np.stack([meas + 1.0]) for g in "SACL"}}, zero, ORIGINS)["arm"]["S"]
    assert all(np.isnan(v) for v in out["nrmse_by_hour"]) and np.isfinite(out["mae_kwh"])


def test_records_are_written_as_valid_json_with_null_for_non_finite_numbers(tmp_path):
    import json

    from pi5rc_Benchmark.poc import clean, write

    write(tmp_path / "r.json", clean({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float64("nan")}))
    text = (tmp_path / "r.json").read_text()
    assert "NaN" not in text and "Infinity" not in text and json.loads(text) == {"a": None, "b": [1.0, None], "c": None}
