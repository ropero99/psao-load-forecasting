"""E3 driver: verdict rule and an end-to-end smoke run on the four-group toy campaign."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiment_e3 import PRIOR_DIAGNOSTIC_TOLERANCE, run_e3, verdict
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_verdict_rule():
    good = {"adjusted_p": 0.01, "interval": [-5.0, -1.0], "p_value": 0.01}
    bad = {"adjusted_p": 0.4, "interval": [-1.0, 3.0], "p_value": 0.4}
    one = {"A": good, "C": bad}
    none = {"A": bad, "C": bad}
    assert verdict(good, {"A": good, "C": good}) == "supported"
    assert verdict(bad, one) == "partially supported"
    assert verdict(bad, none) == "not supported"
    assert verdict(good, none, identifiable=False) == "inconclusive"
    assert PRIOR_DIAGNOSTIC_TOLERANCE == 2.0


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e3_runs_end_to_end_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e3(campaign, load_calendar(CALENDAR), seeds=(42, 1337), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3, 1e-1), "max_nfev": 80}, bootstrap_repetitions=80)
    assert set(record["verdicts"]) == {"H3a", "H3c", "H3d"}
    assert all(v in {"supported", "partially supported", "not supported", "inconclusive"} for v in record["verdicts"].values())
    assert all("adjusted_p" in r for r in record["contrasts"].values() if r["p_value"] is not None)
    diag = record["prior_diagnostic"]
    assert np.isfinite(diag["error_cost_pp"]) and diag["tolerance_pp"] == 2.0
    assert set(diag["weight_selection"]) == {"S", "A", "C", "L"}
    for g in ("S", "A", "C", "L"):
        assert record["draws_by_arm"]["full"][g].shape == (2, 48, 24)
        assert record["draws_by_arm"]["free_head"][g].shape == (48, 24)
    assert record["draws_by_arm"]["aggregate"].shape == (2, 48, 24)
    assert set(record["scores"]) >= {"full", "no_prior", "free_head", "aggregate", "single_damping_scheduled"}
    assert record["scores"]["full"] < 40.0


def test_level_diagnostic_places_the_aggregate_level_beside_the_measured_one():
    import numpy as np
    from pi5rc_Benchmark.experiment_e3 import level_diagnostic

    meas = np.full((4, 24), 10.0)
    agg = np.stack([np.full((4, 24), 13.0), np.full((4, 24), 12.0)])
    four = np.full((2, 4, 24), 10.5)
    out = level_diagnostic(agg, four, meas, train_level={"fitted": 9.0, "measured": 9.0})
    assert out["measured_mean_kwh"] == 10.0
    assert abs(out["aggregate_mean_kwh"] - 12.5) < 1e-12 and abs(out["aggregate_over_measured"] - 1.25) < 1e-12
    assert abs(out["four_group_over_measured"] - 1.05) < 1e-12
    assert out["train_fitted_over_measured"] == 1.0 and out["bias_is_in_the_test_block"] is True


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e3_gives_the_same_arms_with_two_workers():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 30}, "bootstrap_repetitions": 30}
    a = run_e3(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e3(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    for arm in ("full", "no_prior", "single_damping"):
        for g in "SACL":
            # BLAS summation order differs between a threaded parent and single-thread workers: equal to round-off
            np.testing.assert_allclose(a["draws_by_arm"][arm][g], b["draws_by_arm"][arm][g], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(a["draws_by_arm"]["aggregate"], b["draws_by_arm"]["aggregate"], rtol=1e-6, atol=1e-6)
    assert a["verdicts"] == b["verdicts"]
    for key, value in a["aggregate_level"].items():
        assert np.isclose(value, b["aggregate_level"][key], rtol=1e-6) if not isinstance(value, bool) else value == b["aggregate_level"][key]
