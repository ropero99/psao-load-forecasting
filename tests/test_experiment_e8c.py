"""E8.c (protocol v11, level T): relative error of the identified tau against the known toy truth, four groups,
bootstrap interval over draws (independent toy worlds); verdict rule; old E8 record unchanged."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc.forecast import make_parameters
from pi5rc.loss_prior import time_constant
from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark import experiment_e8
from pi5rc_Benchmark.toy_world import TRUE_TAU_HOURS, make_toy_campaign, true_parameters

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
needs_data = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
FIT = {"mu_grid": (1e-3,), "max_nfev": 20}
FOUR = ("S", "A", "C", "L")


def test_verdict_rule_over_four_groups():
    from pi5rc_Benchmark.experiment_e8 import verdict_e8c

    w, o, i = "within", "outside", "inconclusive"
    assert verdict_e8c({g: w for g in FOUR}) == "supported"
    assert verdict_e8c({"S": w, "A": o, "C": w, "L": w}) == "partially supported"
    assert verdict_e8c({"S": o, "A": o, "C": o, "L": w}) == "partially supported"
    assert verdict_e8c({g: o for g in FOUR}) == "not supported"
    assert verdict_e8c({"S": w, "A": w, "C": i, "L": w}) == "inconclusive"
    assert verdict_e8c({"S": o, "A": o, "C": o, "L": i}) == "inconclusive"


def test_declared_thresholds_and_groups():
    assert experiment_e8.THRESHOLD_E8C == 0.15 and experiment_e8.LIMIT_E8C_T2 == 0.30
    assert experiment_e8.GROUPS_E8C == FOUR


def test_true_tau_is_the_declared_centre_for_every_world_seed():
    """truth parameters[group][5] / kc is the true tau: 5, 6, 4 and 7 h whatever the seed of the shares."""
    for seed in (1, 2, 3):
        for g, theta in true_parameters(seed).items():
            assert float(time_constant(make_parameters(theta))) == pytest.approx(TRUE_TAU_HOURS[g])
    assert tuple(TRUE_TAU_HOURS.values()) == (5.0, 6.0, 4.0, 7.0)


@pytest.fixture(scope="module")
def record():
    from pi5rc_Benchmark.experiment_e8 import run_e8c

    return run_e8c(DATASETS, CALENDAR, seeds=(42, 1337), fit_kwargs=FIT, gate={g: True for g in FOUR}, bootstrap_repetitions=50)


@needs_data
def test_record_shape_for_a_gate_runner(record):
    assert set(record) >= {"groups", "verdict", "threshold", "draws"}
    assert record["threshold"] == 0.15
    assert record["verdict"] in {"supported", "partially supported", "not supported", "inconclusive"}
    assert tuple(record["groups"]) == FOUR
    assert len(record["draws"]) == 2 and len({d["effective_seed"] for d in record["draws"]}) == 2
    for g, row in record["groups"].items():
        assert {"relative_errors", "tau_hat", "tau_true", "mean_error", "interval", "within_tolerance", "state", "fit_failed"} <= set(row)
        assert len(row["relative_errors"]) == 2 and row["fit_failed"] is False
        assert row["tau_true"] == [pytest.approx(TRUE_TAU_HOURS[g])] * 2
        assert len(row["interval"]) == 2 and row["interval"][0] <= row["interval"][1]
        assert row["state"] in {"within", "outside"}


@needs_data
def test_relative_error_is_against_the_toy_truth(record):
    for row in record["groups"].values():
        for err, hat, true in zip(row["relative_errors"], row["tau_hat"], row["tau_true"]):
            assert err == pytest.approx(abs(hat - true) / true)
        assert row["mean_error"] == pytest.approx(np.mean(row["relative_errors"]))


@needs_data
def test_threshold_is_a_parameter_and_decides_the_state():
    from pi5rc_Benchmark.experiment_e8 import run_e8c

    kw = {"seeds": (42,), "fit_kwargs": FIT, "gate": {g: True for g in FOUR}, "bootstrap_repetitions": 20}
    loose = run_e8c(DATASETS, CALENDAR, threshold=1e6, **kw)
    tight = run_e8c(DATASETS, CALENDAR, threshold=0.0, **kw)
    assert loose["threshold"] == 1e6 and loose["verdict"] == "supported"
    assert tight["threshold"] == 0.0 and tight["verdict"] == "not supported"
    assert all(r["state"] == "outside" for r in tight["groups"].values())


@needs_data
def test_a_failed_gate_makes_the_group_and_verdict_inconclusive():
    from pi5rc_Benchmark.experiment_e8 import run_e8c

    rec = run_e8c(DATASETS, CALENDAR, seeds=(42,), fit_kwargs=FIT, gate={"S": True, "A": True, "C": False, "L": True}, bootstrap_repetitions=20)
    assert rec["groups"]["C"]["state"] == "inconclusive" and rec["verdict"] == "inconclusive"


@needs_data
def test_draws_are_distinct_worlds(record):
    """Two draws give different taus: the CI is over worlds, not over a deterministic fit."""
    assert any(len(set(r["tau_hat"])) == 2 for r in record["groups"].values())


@needs_data
def test_old_e8_record_is_unchanged():
    """PRESERVE: E8 stays groups S and L, 10 % tolerance, interval None, one evaluation, the same numbers."""
    from pi5rc_Benchmark.experiment_e8 import GROUPS, TOLERANCE, run_e8

    assert GROUPS == ("S", "L") and TOLERANCE == 0.10
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR, variant="T0_base")  # the numbers below were taken on the former T0
    rec = run_e8(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, fit_kwargs=FIT,
                 gate={"S": True, "L": True}, bootstrap_repetitions=20)
    assert set(rec) == {"groups", "verdict", "draws"} and set(rec["groups"]) == {"S", "L"}
    assert rec["verdict"] == "not supported"
    assert rec["draws"] == [{"seed": 42, "repetition": 0, "effective_seed": 1297353400}]
    assert [rec["groups"][g]["state"] for g in "SL"] == ["outside", "outside"]
    expected = {"S": {"tau_2.5h": 0.5219824910737906, "tau_9h": 1.1855557539020383, "shares_flat": 0.22096170655570624,
                      "first_80": 0.01183880345314953, "last_80": 0.12310424662740613, "central_80": 0.11957351162753466},
                "L": {"tau_2.5h": 0.20296772931103202, "tau_9h": 0.7377490840468195, "shares_flat": 0.25764262794549714,
                      "first_80": 0.06730645152641233, "last_80": 0.004212978559356036, "central_80": 0.1933047664717066}}
    for g, variants in expected.items():
        for name, value in variants.items():
            row = rec["groups"][g]["variants"][name]
            assert row["relative_change"] == pytest.approx(value, rel=1e-6) and row["interval"] is None
            assert row["within_tolerance"] == (value <= 0.10)
