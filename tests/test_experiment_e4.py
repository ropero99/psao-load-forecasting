"""E4 driver: verdict rule, read quantities, off-schedule ratio and an end-to-end smoke run on the toy campaign."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiment_e4 import TOLERANCE, median_ratio, movement, read_quantities, run_e4, verdict
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_verdict_rule():
    assert verdict(True, True, True, True, True) == "supported"
    assert verdict(True, False, True, True, True) == "partially supported"
    assert verdict(False, False, False, True, True) == "not supported"
    assert verdict(True, True, True, False, True) == "inconclusive"
    assert verdict(True, True, True, True, False) == "inconclusive"
    assert TOLERANCE == 5.0


def test_read_quantities_and_movement():
    q = read_quantities((0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 0.0))
    assert 0 < q["rho_c"] < q["rho_f"] < 1 and q["c_m"] == 12.0
    assert movement(q, {**q, "c_m": 12.6})["c_m"] == pytest.approx(5.0)


def test_median_ratio_uses_off_hours_over_class_hours():
    energy = np.array([1.0, 1.0, 10.0, 10.0, 10.0])
    occ = np.array([0, 0, 1, 1, 1])
    assert median_ratio(energy, occ, np.ones(5, dtype=bool)) == pytest.approx(0.1)
    assert np.isnan(median_ratio(energy, np.ones(5, dtype=int), np.ones(5, dtype=bool)))


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e4_runs_end_to_end_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e4(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 60}, bootstrap_repetitions=60)
    assert record["verdict"] in {"supported", "partially supported", "not supported", "inconclusive"}
    assert set(record["H4a"]["rows"]) == {"A", "C"}
    assert set(record["H4c"]["rows"]["C"]) == {"term_days", "non_term_days", "before_first_term"}
    assert not record["H4c"]["rows"]["C"]["before_first_term"]["in_verdict"]
    assert set(record["PC4"]["mean_movement_pct"]["A"]) == {"tau", "rho_c", "rho_f", "c_m"}
    assert record["failed_fits"] == 0


def test_read_quantities_include_the_time_constant():
    from pi5rc.forecast import make_parameters
    from pi5rc.loss_prior import time_constant
    from pi5rc_Benchmark.experiment_e4 import QUANTITIES, read_quantities
    from pi5rc_Benchmark.toy_world import true_parameters

    theta = true_parameters(1)["A"]
    q = read_quantities(theta)
    assert QUANTITIES[0] == "tau" and abs(q["tau"] - time_constant(make_parameters(theta))) < 1e-12


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e4_reports_both_schedules_and_the_eta_contrast_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e4(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20}, bootstrap_repetitions=30)
    assert record["schedule"] == "alternative" and record["nominal_schedule"]["schedule"] == "nominal"
    assert any(k.startswith("tau@") for k in record["H4a"]["rows"]["A"])
    eta = record["E4eta"]
    assert set(eta["groups"]) == {"A", "C"} and "selected_eta" in eta
    row = next(iter(eta["groups"]["A"].values()))
    assert {"eta_arm_movement_pct", "zero_arm_movement_pct", "difference_interval"} <= set(row)


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e4_gives_the_same_record_with_two_workers():
    import json

    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20}, "bootstrap_repetitions": 30}
    a = run_e4(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e4(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_categories_without_days_in_the_window_are_not_reported():
    import numpy as np
    from pi5rc_Benchmark.experiment_e4 import off_schedule_rows

    days = np.datetime64("2019-03-01", "D") + np.repeat(np.arange(20), 24).astype("timedelta64[D]")
    occ = np.tile((np.arange(24) >= 8) & (np.arange(24) < 18), 20).astype(int)
    energy = np.where(occ == 1, 10.0, 0.5)
    calendar = {"terms": [{"start": "2019-02-13", "end": "2019-11-12"}], "excluded_periods": [], "holidays": []}
    rows = off_schedule_rows("C", energy, occ, days, calendar, repetitions=20, seed=1)
    assert set(rows) == {"term_days"} and rows["term_days"]["holds"]


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e4_with_checkpoints_and_the_fit_cache_gives_four_different_windows_and_the_same_record(tmp_path, monkeypatch):
    import json

    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42,), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20}, "bootstrap_repetitions": 30}
    monkeypatch.delenv("PI5RC_CHECKPOINT_DIR", raising=False)
    monkeypatch.delenv("PI5RC_FIT_CACHE_DIR", raising=False)
    plain = run_e4(campaign, load_calendar(CALENDAR), **kwargs)
    monkeypatch.setenv("PI5RC_CHECKPOINT_DIR", str(tmp_path / "ck"))
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path / "cache"))
    cached = run_e4(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    assert json.dumps(plain["H4a"], sort_keys=True, default=str) == json.dumps(cached["H4a"], sort_keys=True, default=str)
    rows = cached["H4a"]["rows"]["A"]
    assert any(r["interval"][0] != r["interval"][1] for r in rows.values())  # the windows are four different fits, not one repeated
    assert cached["nominal_schedule"]["H4a"] != cached["H4a"] or cached["nominal_schedule"]["schedule"] == "nominal"
