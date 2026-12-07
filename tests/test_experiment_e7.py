"""E7 driver: verdict rule, black-box inputs and an end-to-end smoke run on the toy campaign."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiment_e7 import blackbox_features, run_e7, verdict
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_verdict_rule():
    assert verdict(True, True, False) == "supported"
    assert verdict(True, False, False) == "partially supported"
    assert verdict(False, True, False) == "not supported"
    assert verdict(False, False, False) == "not supported"
    assert verdict(True, True, True) == "inconclusive"


def test_blackbox_features_drop_only_the_physics_columns():
    x = np.arange(24, dtype=float).reshape(2, 12) + 1
    y = blackbox_features(x)
    np.testing.assert_array_equal(y[:, :9], x[:, :9])
    assert not y[:, 9:].any() and x[:, 9:].all()


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e7_runs_end_to_end_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e7(campaign, load_calendar(CALENDAR), seeds=(42, 1337), repetitions=1, baselines=("persistence",),
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 40}, corrector_kwargs={"max_epochs": 40},
                    bootstrap_repetitions=40)
    assert set(record["verdict"]) == {"S", "A", "C", "L"}
    assert set(record["verdict"].values()) <= {"supported", "partially supported", "not supported", "inconclusive"}
    assert set(record["contrasts"]) == {"H7a", "H7b"}
    assert all({"H7a", "H7b", "H7c"} <= set(v) for v in record["contrasts_by_group"].values())
    for arm in ("physics", "hybrid", "blackbox", "mlp_data_only", "profile_cubic", "persistence"):
        assert record["draws_by_arm"][arm]["A"].shape == (2, 48, 24)
    assert set(record["per_group"]) == {"S", "A", "C", "L"}


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e7_gives_the_same_arms_with_two_workers():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "baselines": ("persistence",), "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 30},
              "corrector_kwargs": {"max_epochs": 20}, "bootstrap_repetitions": 30}
    a = run_e7(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e7(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    for arm, per_group in a["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, b["draws_by_arm"][arm][g])
    assert a["verdict"] == b["verdict"] and a["per_group"] == b["per_group"]


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_the_comparison_argument_unset_gives_the_same_record_as_before_and_none_of_its_block():
    """PRESERVE: `comparison=None` (the default) is the E7 run of every other caller; the keys of its record are the old ones."""
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42,), "repetitions": 1, "baselines": ("persistence",), "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20},
              "corrector_kwargs": {"max_epochs": 10}, "bootstrap_repetitions": 20}
    a = run_e7(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e7(campaign, load_calendar(CALENDAR), comparison=None, **kwargs)
    assert set(a) == set(b) and "comparison" not in a
    for arm, per_group in a["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, b["draws_by_arm"][arm][g])
    assert a["scores"] == b["scores"] and a["verdict"] == b["verdict"] and a["contrasts"] == b["contrasts"]


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_the_default_h7a_stays_the_diebold_mariano_contrast_of_the_hln_test():
    """PRESERVE (toy path): without `e7a_test` the H7a row has the keys and the p-value of `contrast_row`, as before S36 B2
    and campus-v17 S2. The toy gate computes its own Giacomini-White reading; the campus runner asks for it explicitly
    (next test)."""
    from pi5rc_Benchmark.experiment_e3 import contrast_row, contrast_values
    from pi5rc_Benchmark.experiments import measured_windows, test_origins

    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e7(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, baselines=("persistence",), fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20},
                    corrector_kwargs={"max_epochs": 10}, bootstrap_repetitions=30)
    origins = test_origins(campaign)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in record["per_group"]}
    d = sum(contrast_values(record["draws_by_arm"]["hybrid"][g], record["draws_by_arm"]["physics"][g], meas[g]) for g in meas)
    expected = contrast_row(d, repetitions=30, seed=7)
    row = record["contrasts"]["H7a"]
    assert {k: row[k] for k in expected} == expected and set(row) <= {*expected, "adjusted_p"}
    assert "descriptive_only" not in record and set(record["verdict"].values()) <= {"supported", "partially supported", "not supported", "inconclusive"}
    assert "e7a_test" not in record


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_G1_the_campus_option_judges_h7a_by_unconditional_giacomini_white_with_dm_hln_descriptive():
    """campus-v17 S2, v17 lines 39, 296, 466: E7.a by `stats.gw_test(d, 1, instrument="constant", window="fixed")` on the
    per-origin differential, pooled and in each group; the DM-HLN statistic and p-value stay beside it as a descriptive
    entry; E7.b, the arms and the draws are those of the default path; the Holm family keeps the two contrasts."""
    from pi5rc_Benchmark.experiment_e3 import contrast_row, contrast_values
    from pi5rc_Benchmark.experiments import measured_windows, test_origins
    from pi5rc_Benchmark.stats import gw_test, holm

    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42,), "repetitions": 1, "baselines": ("persistence",), "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20},
              "corrector_kwargs": {"max_epochs": 10}, "bootstrap_repetitions": 30}
    record = run_e7(campaign, load_calendar(CALENDAR), e7a_test="giacomini-white", **kwargs)
    origins = test_origins(campaign)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in record["per_group"]}
    arms = record["draws_by_arm"]

    def expected(d, seed):
        dm, gw = contrast_row(d, repetitions=30, seed=seed), gw_test(d, 1, instrument="constant", window="fixed")
        return dm, gw

    pooled = sum(contrast_values(arms["hybrid"][g], arms["physics"][g], meas[g]) for g in meas)
    rows = [(record["contrasts"], pooled)] + [(record["contrasts_by_group"][g], contrast_values(arms["hybrid"][g], arms["physics"][g], meas[g])) for g in meas]
    for family, d in rows:
        dm, gw = expected(d, 7)
        row = family["H7a"]
        assert row["test"] == "giacomini-white" and row["df"] == 1
        assert row["statistic"] == gw["statistic"] and row["p_value"] == gw["p_value"]
        assert row["dm_descriptive"] == {"statistic": dm["statistic"], "p_value": dm["p_value"]}
        assert row["mean_differential"] == dm["mean_differential"] and row["interval"] == dm["interval"]
        assert "test" not in family["H7b"]
        usable = [k for k in ("H7a", "H7b") if family[k]["p_value"] is not None]
        assert [family[k]["adjusted_p"] for k in usable] == holm([family[k]["p_value"] for k in usable])
    assert record["e7a_test"] == "giacomini-white" and "public" not in record and "descriptive_only" not in record
    default = run_e7(campaign, load_calendar(CALENDAR), **kwargs)
    for arm, per_group in default["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, arms[arm][g])
    strip = lambda r: {k: v for k, v in r.items() if k != "adjusted_p"}
    assert strip(default["contrasts"]["H7b"]) == strip(record["contrasts"]["H7b"])
    with pytest.raises(ValueError):
        run_e7(campaign, load_calendar(CALENDAR), e7a_test="clark-west", **kwargs)
