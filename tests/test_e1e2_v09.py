"""E1/E2 of protocol v09: schedules, reference arms and the H1 verdict per regime."""

from types import SimpleNamespace

import numpy as np

from pi5rc.occupancy import build_occupancy
from pi5rc_Benchmark.experiments import (
    REFERENCE_ARMS,
    baseline_predictions,
    declared_inputs,
    h1_verdicts,
    regime_significance,
)

WEEKS = 20
N = 24 * 7 * WEEKS
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)
DAY = STAMPS.astype("datetime64[D]")
HOUR = (STAMPS - DAY.astype("datetime64[h]")).astype(int)
WEEKDAY = (DAY.astype(np.int64) + 3) % 7
TRAIN = slice(0, 24 * 7 * 15)
CAL = {
    "opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 6, "end_hour": 18},
    "terms": [{"start": "2024-01-01", "end": "2024-03-10"}],
    "excluded_periods": [],
    "holidays": [],
}
TEMP = 22 + 5 * np.sin(np.arange(N) / 19.0)


def _campaign():
    day = (HOUR >= 6) & (HOUR < 18) & (WEEKDAY <= 3)  # Fridays idle
    base = np.where(day, 11.0, 1.0)
    groups = {g: base + 0.1 * (TEMP - 22) for g in "SACL"}
    return SimpleNamespace(
        timestamps=STAMPS, groups=groups, outdoor=TEMP,
        blocks={"train": TRAIN, "validation": slice(TRAIN.stop, TRAIN.stop + 24 * 7 * 2), "test": slice(TRAIN.stop + 24 * 7 * 2, N)},
        splits={},
    )


def test_the_schedule_choice_changes_only_the_scheduled_groups():
    c = _campaign()
    nominal = declared_inputs(c, CAL)
    alt = declared_inputs(c, CAL, schedule="alternative")
    np.testing.assert_array_equal(nominal["occupancy"]["A"], build_occupancy(STAMPS, "A", CAL))
    assert (nominal["occupancy"]["A"] != alt["occupancy"]["A"]).any()
    for g in "SL":
        np.testing.assert_array_equal(nominal["occupancy"][g], alt["occupancy"][g])


def test_reference_arms_are_deterministic_forecasts_of_the_right_shape():
    c = _campaign()
    origins = [TRAIN.stop + 24 * 7 * 2 + 24 * i for i in range(5)]
    assert REFERENCE_ARMS == ("profile_cubic", "seasonal_naive_168")
    for name in REFERENCE_ARMS:
        out = baseline_predictions(c, name, "one_step", 7, origins)
        assert set(out) == set("SACL") and all(v.shape == (5, 24) for v in out.values())


def _draws(noise_physics, noise_other, seed=3):
    rng = np.random.default_rng(seed)
    meas = rng.uniform(5, 15, size=(48, 24))
    arms = {}
    for arm, s in (("physics", noise_physics), ("other", noise_other)):
        arms[arm] = {g: np.stack([meas + rng.normal(0, s, meas.shape) for _ in range(4)]) for g in "SACL"}
    c = SimpleNamespace(groups={g: np.concatenate([np.zeros(100), meas.ravel()]) for g in "SACL"})
    return arms, c, [100 + 24 * i for i in range(48)]


def test_h1_is_read_per_regime_and_supported_when_physics_wins_everywhere():
    arms, c, origins = _draws(0.1, 2.0)
    rows = regime_significance(arms, c, origins, "physics", ["other"], repetitions=200)
    assert {r["regime"] for r in rows} == {"scheduled", "always_conditioned"}
    verdicts = h1_verdicts(rows)
    assert verdicts == {"scheduled": "supported", "always_conditioned": "supported"}


def test_h1_is_not_supported_when_physics_loses():
    arms, c, origins = _draws(2.0, 0.1)
    verdicts = h1_verdicts(regime_significance(arms, c, origins, "physics", ["other"], repetitions=200))
    assert verdicts == {"scheduled": "not supported", "always_conditioned": "not supported"}


def test_a_failed_or_undecided_gate_conditions_the_single_mode_reading_only():
    arms, c, origins = _draws(0.1, 2.0)
    rows = regime_significance(arms, c, origins, "physics", ["other"], repetitions=200)
    failed = h1_verdicts(rows, gate={"S": True, "L": False})
    assert failed == {"scheduled": "supported", "always_conditioned": "not evaluable"}
    undecided = h1_verdicts(rows, gate={"S": True, "L": None})
    assert undecided["always_conditioned"] == "inconclusive"


def test_the_forecast_experiment_gives_the_same_records_with_two_workers():
    from pathlib import Path

    from pi5rc.occupancy import load_calendar
    from pi5rc_Benchmark.experiments import run_forecast_experiment
    from pi5rc_Benchmark.toy_world import make_toy_campaign

    datasets = Path(__file__).resolve().parents[1] / "datasets"
    calendar = datasets / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
    if not calendar.exists():
        import pytest

        pytest.skip("the campaign or its calendar is not present")
    campaign, _ = make_toy_campaign(datasets, calendar)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 30},
              "baselines": ("persistence",), "bootstrap_repetitions": 30}
    serial = run_forecast_experiment(campaign, load_calendar(calendar), "one_step", **kwargs)
    parallel = run_forecast_experiment(campaign, load_calendar(calendar), "one_step", workers=2, **kwargs)
    for arm, per_group in serial["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, parallel["draws_by_arm"][arm][g])
    assert serial["h1"] == parallel["h1"]


def test_h1_is_combined_across_the_two_horizons():
    from pi5rc_Benchmark.experiments import combine_h1

    s, n, i, g = "supported", "not supported", "inconclusive", "not evaluable"
    one = {"scheduled": s, "always_conditioned": s}
    assert combine_h1(one, {"scheduled": s, "always_conditioned": n}) == {"scheduled": "supported", "always_conditioned": "partially supported"}
    assert combine_h1({"scheduled": n, "always_conditioned": i}, {"scheduled": n, "always_conditioned": i}) == {"scheduled": "not supported", "always_conditioned": "inconclusive"}
    assert combine_h1({"scheduled": n, "always_conditioned": g}, {"scheduled": s, "always_conditioned": s}) == {"scheduled": "partially supported", "always_conditioned": "not evaluable"}


def test_e1_and_e7_records_carry_the_secondary_measures():
    from pathlib import Path

    import pytest
    from pi5rc.occupancy import load_calendar
    from pi5rc_Benchmark.experiments import run_forecast_experiment
    from pi5rc_Benchmark.toy_world import make_toy_campaign

    datasets = Path(__file__).resolve().parents[1] / "datasets"
    calendar = datasets / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
    if not calendar.exists():
        pytest.skip("the campaign or its calendar is not present")
    campaign, _ = make_toy_campaign(datasets, calendar)
    rec = run_forecast_experiment(campaign, load_calendar(calendar), "day_ahead", seeds=(42,), repetitions=1,
                                  fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20}, baselines=("persistence",), bootstrap_repetitions=20)
    one = rec["secondary"]["physics"]["S"]
    assert set(one) == {"mae_kwh", "rmse_kwh", "per_step_mae", "error_growth_per_step", "nrmse_by_hour"} and len(one["per_step_mae"]) == 24


def test_the_fit_cache_gives_the_same_physics_forecasts_and_leaves_the_stochastic_arms_alone(tmp_path, monkeypatch):
    from pathlib import Path

    import pytest
    from pi5rc.occupancy import load_calendar
    from pi5rc_Benchmark.experiments import run_forecast_experiment
    from pi5rc_Benchmark.toy_world import make_toy_campaign

    datasets = Path(__file__).resolve().parents[1] / "datasets"
    calendar = datasets / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
    if not calendar.exists():
        pytest.skip("the campaign or its calendar is not present")
    campaign, _ = make_toy_campaign(datasets, calendar)
    kwargs = {"seeds": (42, 1337), "repetitions": 2, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 40},
              "baselines": ("persistence",), "bootstrap_repetitions": 20}
    monkeypatch.delenv("PI5RC_FIT_CACHE_DIR", raising=False)
    plain = run_forecast_experiment(campaign, load_calendar(calendar), "one_step", **kwargs)
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path / "cache"))
    cached = run_forecast_experiment(campaign, load_calendar(calendar), "one_step", workers=2, **kwargs)
    for g in "SACL":
        a, b = plain["draws_by_arm"]["physics"][g], cached["draws_by_arm"]["physics"][g]
        assert np.allclose(a, b, rtol=2e-2, atol=1e-2)  # the physics is the same fit in every draw
        assert np.array_equal(b[0], b[3])  # and in the cached run every draw is that fit
        assert np.array_equal(plain["draws_by_arm"]["persistence"][g], cached["draws_by_arm"]["persistence"][g])
    assert len(list((tmp_path / "cache").glob("*.pkl"))) > 0
