"""E8 (protocol v09): sensitivity of tau to the prior; verdict rule, variants and a toy smoke run."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc.loss_prior import PRIOR_V08
from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiment_e8 import TOLERANCE, prior_variants, run_e8, sub_windows, verdict
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_verdict_rule_per_group_states():
    w, o, i = "within", "outside", "inconclusive"
    assert verdict({"S": w, "L": w}) == "supported"
    assert verdict({"S": w, "L": o}) == "partially supported"
    assert verdict({"S": o, "L": w}) == "partially supported"
    assert verdict({"S": o, "L": o}) == "not supported"
    assert verdict({"S": w, "L": i}) == "inconclusive"
    assert verdict({"S": i, "L": i}) == "inconclusive"


def test_prior_variants_move_only_what_the_protocol_names():
    variants = prior_variants()
    assert TOLERANCE == 0.10 and set(variants) == {"tau_2.5h", "tau_9h", "shares_flat"}
    assert variants["tau_2.5h"]["tau"] == (2.5, 0.6) and variants["tau_9h"]["tau"] == (9.0, 0.6)
    flat = variants["shares_flat"]
    assert [flat["shares"][n][0] for n in ("h_ms", "h_is", "h_ve", "h_em", "h_w")] == [0.30, 0.30, 0.20, 0.10, 0.10]
    for n, (_, width) in PRIOR_V08["shares"].items():
        assert flat["shares"][n][1] == width
    assert flat["tau"] == PRIOR_V08["tau"]
    assert PRIOR_V08["tau"] == (4.5, 0.6) and PRIOR_V08["shares"]["h_ms"][0] == 0.52  # never mutated


def test_sub_windows_are_80_percent_of_the_training_block():
    windows = sub_windows(slice(100, 600))
    assert windows == {"first_80": slice(100, 500), "last_80": slice(200, 600), "central_80": slice(150, 550)}


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e8_runs_end_to_end_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e8(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 40}, gate={"S": True, "L": True}, bootstrap_repetitions=40)
    assert record["verdict"] in {"supported", "partially supported", "not supported", "inconclusive"}
    assert set(record["groups"]) == {"S", "L"}
    for g in "SL":
        row = record["groups"][g]
        assert set(row["variants"]) == {"tau_2.5h", "tau_9h", "shares_flat", "first_80", "last_80", "central_80"}
        for v in row["variants"].values():
            assert {"relative_change", "interval", "within_tolerance", "rho_c_change"} <= set(v)


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_a_failed_gate_makes_the_group_and_the_verdict_inconclusive():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e8(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20}, gate={"S": True, "L": False}, bootstrap_repetitions=20)
    assert record["groups"]["L"]["state"] == "inconclusive" and record["verdict"] == "inconclusive"


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e8_gives_the_same_record_with_two_workers():
    import json

    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20},
              "gate": {"S": True, "L": True}, "bootstrap_repetitions": 30}
    a = run_e8(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e8(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
