"""E1 and E2 drivers on the four-group toy campaign (smoke test of the whole forecasting flow)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiments import (
    REGIMES,
    declared_inputs,
    draw_seeds,
    run_forecast_experiment,
)
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
pytestmark = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")


@pytest.fixture(scope="module")
def toy():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    return campaign, load_calendar(CALENDAR)


def test_draw_seeds_are_deterministic_and_distinct():
    a, b = draw_seeds(), draw_seeds()
    assert a == b and len(a) == 20
    assert len({d["effective_seed"] for d in a}) == 20
    assert [d["seed"] for d in a[:5]] == [42] * 5


def test_declared_inputs_follow_the_rules(toy):
    campaign, calendar = toy
    inputs = declared_inputs(campaign, calendar)
    assert inputs["auxiliary"]["S"] == 0.0 and inputs["auxiliary"]["L"] == 0.0
    assert 0.0 < inputs["auxiliary"]["A"] < 0.2 and 0.1 < inputs["auxiliary"]["C"] < 0.6
    assert all(np.all(inputs["occupancy"][g] == 1) for g in REGIMES["always_conditioned"])


def test_e2_day_ahead_runs_end_to_end_and_the_physics_arm_is_competitive_on_the_toy(toy):
    campaign, calendar = toy
    record = run_forecast_experiment(
        campaign, calendar, "day_ahead", seeds=(42,), repetitions=1,
        fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 100}, dlinear_params={"epochs": 3}, bootstrap_repetitions=100,
    )
    scores = record["scores"]
    assert set(scores) == {"physics", "physics_nominal", "persistence", "lightgbm", "dlinear", "profile_cubic", "seasonal_naive_168"}
    assert record["schedule"] == "alternative" and set(record["h1"]) == set(REGIMES)
    for arm in scores.values():
        assert set(arm["group"]) == {"S", "A", "C", "L"} and set(arm["regime"]) == set(REGIMES)
        assert np.isfinite(arm["pooled"])
    assert scores["physics"]["pooled"] < 30.0
    assert len(record["significance"]) == 20 and len(record["regime_significance"]) == 10 and record["origins"][0] == campaign.blocks["test"].start
    assert all("adjusted_p" in r for r in record["significance"] if r["p_value"] is not None)
    for g in ("S", "A", "C", "L"):
        assert record["draws_by_arm"]["physics"][g].shape == (1, 48, 24)


def test_e1_one_step_and_the_origin_held_sensitivity_run(toy):
    campaign, calendar = toy
    kwargs = {"seeds": (42,), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 60}, "baselines": ("persistence",), "bootstrap_repetitions": 50}
    e1 = run_forecast_experiment(campaign, calendar, "one_step", **kwargs)
    held = run_forecast_experiment(campaign, calendar, "day_ahead", origin_held=True, **kwargs)
    assert e1["mode"] == "one_step" and held["origin_held"] is True
    assert e1["scores"]["persistence"]["pooled"] < held["scores"]["persistence"]["pooled"] * 5
    assert not np.allclose(e1["draws_by_arm"]["physics"]["C"], held["draws_by_arm"]["physics"]["C"])


def test_the_v08_arm_set_is_still_available_with_the_nominal_schedule(toy):
    campaign, calendar = toy
    record = run_forecast_experiment(
        campaign, calendar, "day_ahead", seeds=(42,), repetitions=1, schedule="nominal", reference_arms=(),
        fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 60}, baselines=("persistence",), bootstrap_repetitions=50,
    )
    assert set(record["scores"]) == {"physics", "persistence"} and len(record["significance"]) == 4
