"""Cap on the emitter retention of the aggregate arm of E3.c (toy gate S14): `run_e3(aggregate_a_cap=None)` and the
optional `a_max` bound of `fit_group` it threads to the aggregate fit only. The default must change nothing; with
0.97 a fit that would land at a ~ 0.997 (a state that does not converge on the 168 h forecast context) is held below
the cap and the aggregate is forecast consistently."""

import inspect
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.fit_real import bounds_for, fit_group
from pi5rc.forecast import forecast_origins
from pi5rc.groups import FOUR_GROUPS
from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark import experiment_e3, poc
from pi5rc_Benchmark.experiment_e3 import aggregate_inputs, run_e3
from pi5rc_Benchmark.experiments import declared_inputs, measured_windows
from pi5rc_Benchmark.experiments import test_origins as _test_origins
from pi5rc_Benchmark.stats import nrmse
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
needs_data = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
CAP = 0.97
PROBE_SEED = 20261001  # the toy seed of poc-config.json; T0a, draw seed 42: the uncapped aggregate lands at a = 0.9968
SMALL = {"seeds": (42,), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20}, "bootstrap_repetitions": 20}


@pytest.fixture(scope="module")
def aggregate():
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR, seed=PROBE_SEED, variant="T0a")
    series, occupancy, auxiliary = aggregate_inputs(campaign, declared_inputs(campaign, load_calendar(CALENDAR), "alternative"))
    origins = _test_origins(campaign)
    meas = sum(measured_windows(campaign.groups[g], origins) for g in FOUR_GROUPS)
    return campaign, series, occupancy, auxiliary, origins, meas


def _fit(aggregate, **extra):
    campaign, series, occupancy, auxiliary, _, _ = aggregate
    return fit_group(series, campaign.outdoor, occupancy, campaign.blocks, auxiliary=auxiliary, seed=42, n_groups=1, mu_grid=(1e-6,), **extra)


def _score(aggregate, fit):
    campaign, _, occupancy, auxiliary, origins, meas = aggregate
    return nrmse(forecast_origins(fit["theta"], fit["psi"], campaign.outdoor, occupancy, origins, auxiliary=auxiliary), meas)


# --- the defaults ---------------------------------------------------------------------------------------------------

def test_the_new_parameters_default_to_none_and_the_default_bounds_are_unchanged():
    assert inspect.signature(run_e3).parameters["aggregate_a_cap"].default is None
    assert inspect.signature(fit_group).parameters["a_max"].default is None
    theta0, psi0 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 50.0, 10.0]), np.array([0.9, 0.2, 0.0, 0.0])
    lo, hi = bounds_for(theta0, psi0)
    assert hi[7] == np.nextafter(1.0, 0.0) and lo[7] == np.nextafter(0.0, 1.0)


def test_the_config_declares_the_cap_for_the_toy_gate_only():
    import json

    config = json.loads((Path(__file__).parents[1] / "pi5rc/poc-config.json").read_text())
    assert config["toy_gate"]["thresholds"]["e3_aggregate_a_cap"] == CAP
    assert "e3_aggregate_a_cap" not in json.dumps({k: v for k, v in config.items() if k != "toy_gate"})
    assert "aggregate_a_cap" not in inspect.signature(poc.run_arms).parameters  # the poc arms never pass it


@needs_data
def test_a_none_cap_changes_nothing_in_the_fit_or_in_the_e3_record():
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR, seed=PROBE_SEED, variant="T0a")
    calendar = load_calendar(CALENDAR)
    default = run_e3(campaign, calendar, **SMALL)
    explicit = run_e3(campaign, calendar, aggregate_a_cap=None, **SMALL)
    assert default["aggregate_a_cap"] is None and explicit["aggregate_a_cap"] is None
    assert default["scores"] == explicit["scores"] and default["aggregate_level"] == explicit["aggregate_level"]
    for name in ("full", "free_head", "aggregate"):
        a, b = default["draws_by_arm"][name], explicit["draws_by_arm"][name]
        if isinstance(a, dict):
            for g in a:
                np.testing.assert_array_equal(a[g], b[g])
        else:
            np.testing.assert_array_equal(a, b)
    assert default["verdicts"] == explicit["verdicts"] and default["contrasts"] == explicit["contrasts"]


@needs_data
def test_fit_group_with_a_none_bound_is_the_same_fit_as_without_the_argument(aggregate):
    plain, explicit = _fit(aggregate), _fit(aggregate, a_max=None)
    assert plain["theta"] == explicit["theta"] and plain["psi"] == explicit["psi"] and plain["bounds"] == explicit["bounds"]


# --- the effect -----------------------------------------------------------------------------------------------------

@needs_data
def test_the_cap_holds_the_aggregate_retention_below_it_and_the_forecast_is_consistent(aggregate):
    free, capped = _fit(aggregate), _fit(aggregate, a_max=CAP)
    assert free["parameters"]["a"] > 0.99  # the known probe: the uncapped fit lands at a ~ 0.997
    assert capped["parameters"]["a"] <= CAP + 1e-12 and capped["bounds"][1][7] == CAP
    assert free["bounds"][1][7] == np.nextafter(1.0, 0.0)
    # the validation loss stays equal (the cap costs the fit nothing); the 168 h restart no longer over-predicts
    assert capped["mu_validation_data_loss"][0] <= 1.1 * free["mu_validation_data_loss"][0]
    uncapped_nrmse, capped_nrmse = _score(aggregate, free), _score(aggregate, capped)
    assert uncapped_nrmse > 50.0 and capped_nrmse < 25.0 and capped_nrmse < uncapped_nrmse / 2


@needs_data
def test_run_e3_with_the_cap_records_it_and_caps_only_the_aggregate_fit():
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR, seed=PROBE_SEED, variant="T0a")
    calendar = load_calendar(CALENDAR)
    capped = run_e3(campaign, calendar, aggregate_a_cap=CAP, **SMALL)
    plain = run_e3(campaign, calendar, **SMALL)
    assert capped["aggregate_a_cap"] == CAP and all(a <= CAP + 1e-12 for a in capped["aggregate_a_fitted"])
    assert set(capped["aggregate_level"]) == set(plain["aggregate_level"])  # the level diagnostic stays as is
    for g in FOUR_GROUPS:  # the four-group arms never see the cap
        np.testing.assert_array_equal(capped["draws_by_arm"]["full"][g], plain["draws_by_arm"]["full"][g])
