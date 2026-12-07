"""E1 and E2 on one public case as ONE always-conditioned group 'S' (odd/tasks/public-level.md, S20, S25, S27, S28).

Everything here is synthetic (a heating world from simulate() with a mask and a segment gap): no data folder."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from pi5rc.forecast import make_parameters
from pi5rc.simulate import simulate
from pi5rc_Benchmark.baselines import fill_masked_load, fit_predict_dlinear, fit_predict_lightgbm, persistence
from pi5rc_Benchmark.data_public import PublicCase, nzertf_setpoint
from pi5rc_Benchmark.experiments import declared_inputs, run_forecast_experiment
from pi5rc_Benchmark.mlp_data_only import fit_predict_mlp_simple
from pi5rc_Benchmark.public_campaign import to_campaign
from pi5rc_Benchmark.splits_public import valid_origins

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
PSI = (0.8, 0.1, 0.0, 0.0)
FIT = {"mu_grid": (1e-3,), "max_nfev": 15}
TINY = {"seeds": (42,), "repetitions": 1, "fit_kwargs": FIT, "dlinear_params": {"epochs": 2},
        "mlp_params": {"max_epochs": 5}, "bootstrap_repetitions": 50, "workers": 1}
ARMS = {"physics", "persistence", "lightgbm", "dlinear", "mlp_data_only_simple"}
BASELINES = ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple")


def synthetic_case(dataset="annex71", test_days=10, outdoor_shift=0.0, gap=True):
    """Heating world, 40 train days, 10 validation days, `test_days` test days; 12 scattered masked hours in the training
    block (load and outdoor temperature NaN there), a 30-hour masked run and a 2-hour segment break in the test block."""
    n = 24 * (50 + test_days)
    rng = np.random.default_rng(5)
    t = np.arange(n)
    outdoor = np.clip(5 + 3.5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.3, n), 0.0, 10.0)
    occ = np.ones(n)
    sim = simulate(make_parameters(TRUE), outdoor, occ, occ.astype(bool), initial_mass=20.0, air_fraction=0.5, occupied=21.0, setback=21.0,
                   capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=11, noise_std=0.0)
    load = sim.energy * (1 + 0.02 * rng.normal(size=n))
    outdoor = outdoor + outdoor_shift * (np.sin(2 * np.pi * t / (24 * 9)) > 0)
    mask = np.zeros(n, dtype=bool)
    scattered = np.array([300, 301, 450, 451, 452, 530, 700, 701, 800, 801, 802, 900])
    mask[scattered] = True
    test0 = 24 * 50
    mask[test0 + 24 * 4 + 5 : test0 + 24 * 4 + 35] = True
    load = np.where(mask, np.nan, load)
    outdoor_case = outdoor.copy()
    outdoor_case[scattered] = np.nan
    segment = np.zeros(n, dtype=int)
    if gap:
        segment[test0 + 24 * 8 + 3 :] = 1
    blocks = {"train": slice(0, 960), "validation": slice(960, 1200), "test": slice(1200, n)}
    mode = np.full(n, "heating", dtype="<U7")
    if dataset == "nzertf":
        third = (np.arange(n) - test0) // (24 * max(test_days // 3, 1))
        mode = np.where(t < test0, "heating", np.array(["heating", "cooling", "other"])[np.clip(third, 0, 2)]).astype("<U7")
    return PublicCase(
        dataset=dataset, case="N2" if dataset == "annex71" else "Y1",
        timestamps=np.datetime64("2019-01-01T00", "h") + t.astype("timedelta64[h]"),
        load=load, outdoor=outdoor_case, setpoint=np.full(n, 21.0), mask=mask, mode=mode, aux=np.zeros(n), segment=segment,
        blocks=blocks, row_offset=0, csv_rows=n,
    )


@pytest.fixture(scope="module")
def case():
    return synthetic_case()


@pytest.fixture(scope="module")
def bundle(case):
    return to_campaign(case)


@pytest.fixture(scope="module")
def e2(bundle):
    campaign, extras = bundle
    return run_forecast_experiment(campaign, None, "day_ahead", baselines=BASELINES, public=extras, **TINY)


# ---- the case as a campaign ----

def test_to_campaign_gives_one_group_with_nan_in_masked_hours_and_the_case_blocks(case, bundle):
    campaign, extras = bundle
    assert set(campaign.groups) == {"S"} and campaign.blocks == case.blocks
    s = campaign.groups["S"]
    assert np.array_equal(np.isnan(s), case.mask) and np.isfinite(campaign.outdoor).all()
    assert extras["valid"].dtype == bool and np.array_equal(extras["valid"], ~case.mask)
    assert extras["groups"] == ("S",) and extras["physics"]["mode"] == "heating" and extras["physics"]["cop0"] == 1.0
    assert np.array_equal(extras["setpoint"], case.setpoint) and np.array_equal(extras["mode_labels"], case.mode)


def test_origins_come_from_valid_origins_and_skip_the_masked_run_and_the_gap(case, bundle):
    campaign, extras = bundle
    for block in ("validation", "test"):
        expected, _ = valid_origins(case, block)
        assert np.array_equal(extras["origins"][block], expected)
    test = extras["origins"]["test"]
    assert len(test) < 10 and len(test) == extras["origin_records"]["test"]["valid"]
    assert all(extras["valid"][o : o + 24].all() for o in test)


def test_inputs_of_the_single_group_are_always_conditioned_with_no_auxiliary(bundle):
    campaign, _ = bundle
    inputs = declared_inputs(campaign, None, "nominal", groups=("S",))
    assert set(inputs["occupancy"]) == {"S"} and np.all(inputs["occupancy"]["S"] == 1) and inputs["auxiliary"] == {"S": 0.0}


def test_nzertf_setpoint_is_21_below_21_c_outdoor_and_24_otherwise_nan_where_unknown():
    out = nzertf_setpoint(np.array([-5.0, 20.99, 21.0, 30.0, np.nan]))
    assert out[:4].tolist() == [21.0, 21.0, 24.0, 24.0] and np.isnan(out[4])


def test_an_nzertf_case_runs_in_abs_mode_with_the_outdoor_rule_setpoint_and_keeps_the_months_as_labels():
    case = synthetic_case("nzertf", test_days=12, outdoor_shift=22.0)
    campaign, extras = to_campaign(case)
    assert extras["physics"]["mode"] == "abs" and extras["physics"]["cop0"] == 1.0
    assert set(np.unique(extras["setpoint"])) == {21.0, 24.0}
    assert np.array_equal(extras["setpoint"] == 21.0, campaign.outdoor < 21.0)
    assert set(extras["mode_labels"]) == {"heating", "cooling", "other"} and extras["by_mode"] is True


# ---- E1 and E2 end to end ----

def test_e2_runs_with_all_arms_one_group_finite_scores_and_the_regime_filtered(e2, bundle):
    campaign, extras = bundle
    assert set(e2["scores"]) == ARMS and e2["mode"] == "day_ahead" and e2["selected_mu"].keys() == {"S"}
    for row in e2["scores"].values():
        assert set(row["group"]) == {"S"} and set(row["regime"]) == {"always_conditioned"} and np.isfinite(row["pooled"])
    assert {r["regime"] for r in e2["regime_significance"]} == {"always_conditioned"} and len(e2["regime_significance"]) == 4
    assert [r["group"] for r in e2["significance"]] == ["S"] * 4 and set(e2["h1"]) == {"always_conditioned"}
    assert e2["draws_by_arm"]["physics"]["S"].shape == (1, len(extras["origins"]["test"]), 24)
    assert np.isfinite(np.concatenate([a["S"].ravel() for a in e2["draws_by_arm"].values()])).all()


def test_e1_one_step_runs_end_to_end(bundle):
    campaign, extras = bundle
    e1 = run_forecast_experiment(campaign, None, "one_step", baselines=BASELINES, public=extras, **TINY)
    assert set(e1["scores"]) == ARMS and all(np.isfinite(r["pooled"]) for r in e1["scores"].values())
    assert e1["mode"] == "one_step"


def test_masked_hours_are_never_in_a_scored_target(e2, case, bundle):
    campaign, extras = bundle
    assert np.array_equal(e2["origins"], extras["origins"]["test"])
    for o in e2["origins"]:
        assert not case.mask[o : o + 24].any() and np.isfinite(campaign.groups["S"][o : o + 24]).all()
    masked_starts = [o for o in range(1200, len(case.mask) - 23, 24) if case.mask[o : o + 24].any()]
    assert masked_starts and not set(masked_starts) & set(e2["origins"].tolist())


def test_the_record_carries_the_origin_counts_usable_hours_and_the_descriptive_flag(e2, case):
    info = e2["public"]
    assert info["origin_counts"] == {"validation": 10, "test": len(e2["origins"])}
    assert info["usable_hours"] == {b: int((~case.mask[sl]).sum()) for b, sl in case.blocks.items()}
    assert set(info["origin_records"]) == {"validation", "test"} and info["groups"] == ["S"]
    assert len(e2["origins"]) < 20 and e2["descriptive_only"] is True


def test_with_twenty_or_more_test_origins_the_tests_are_not_descriptive():
    case = synthetic_case(test_days=24, gap=False)
    campaign, extras = to_campaign(case)
    assert len(extras["origins"]["test"]) >= 20
    record = run_forecast_experiment(campaign, None, "day_ahead", baselines=("persistence",), public=extras, **TINY)
    assert record["descriptive_only"] is False and set(record["scores"]) == {"physics", "persistence"}


def test_an_nzertf_case_reports_the_score_per_mode_label_next_to_the_pooled_one():
    case = synthetic_case("nzertf", test_days=12, outdoor_shift=22.0)
    campaign, extras = to_campaign(case)
    record = run_forecast_experiment(campaign, None, "day_ahead", baselines=("persistence",), public=extras, **TINY)
    by_mode = record["by_mode"]
    assert set(by_mode) <= {"heating", "cooling", "other"} and len(by_mode) >= 2
    assert sum(v["origins"] for v in by_mode.values()) == len(record["origins"])
    for v in by_mode.values():
        assert set(v["scores"]) == {"physics", "persistence"} and all(np.isfinite(x) for x in v["scores"].values())
    assert np.isfinite(record["scores"]["physics"]["pooled"])


def test_an_annex_case_has_no_per_mode_report(e2):
    assert "by_mode" not in e2


def test_reference_arms_are_not_defined_on_masked_data(bundle):
    campaign, extras = bundle
    with pytest.raises(ValueError, match="masked"):
        run_forecast_experiment(campaign, None, "day_ahead", baselines=("persistence",), reference_arms=("seasonal_naive_168",), public=extras, **TINY)


# ---- baselines on masked data (S28) ----

def series_world():
    rng = np.random.default_rng(0)
    n = 24 * 60
    t = np.arange(n)
    series = 10 + 4 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.2, n)
    outdoor = 25 + 3 * np.sin(2 * np.pi * (t - 8) / 24)
    stamps = np.datetime64("2025-01-01T00", "h") + t
    blocks = {"train": slice(0, 24 * 40), "validation": slice(24 * 40, 24 * 50), "test": slice(24 * 50, n)}
    valid = np.ones(n, dtype=bool)
    valid[[200, 201, 250, 600, 601, 602, 603, 900, 24 * 50 + 30]] = False
    origins = np.array([24 * 50 + 24 * i for i in range(2, 6)])
    return series, outdoor, stamps, blocks, valid, origins


def test_masked_values_are_replaced_by_the_value_24_h_earlier_else_interpolated_without_writing_into_the_caller():
    s = np.arange(100, dtype=float) * 2.0
    s[[60, 61, 5, 80, 56]] = [1e9, np.nan, -7.0, 1e9, 1e9]
    valid = np.ones(100, dtype=bool)
    valid[[60, 61, 5, 80, 56]] = False
    before, valid_before = s.copy(), valid.copy()
    out = fill_masked_load(s, valid)
    assert np.array_equal(s, before, equal_nan=True) and np.array_equal(valid, valid_before)
    assert out[60] == s[36] and out[61] == s[37]  # the value 24 h earlier, usable
    assert out[5] == 10.0  # no hour 24 h earlier: linear interpolation between 4 and 6
    assert out[80] == 160.0 and out[56] == 64.0  # 80: 24 h earlier (56) is masked, interpolation; 56: 24 h earlier (32) is usable
    assert np.isfinite(out).all() and np.array_equal(out[valid], s[valid])


def test_baselines_do_not_depend_on_the_values_of_masked_hours():
    series, outdoor, stamps, blocks, valid, origins = series_world()
    garbage = series.copy()
    garbage[~valid] = 1e6
    nan = series.copy()
    nan[~valid] = np.nan
    for mode in ("one_step", "day_ahead"):
        runs = {
            "persistence": lambda s: persistence(s, origins, mode, valid=valid),
            "lightgbm": lambda s: fit_predict_lightgbm(s, outdoor, stamps, blocks, origins, mode, 1, valid=valid),
            "dlinear": lambda s: fit_predict_dlinear(s, blocks, origins, mode, 1, params={"epochs": 2}, valid=valid),
            "mlp": lambda s: fit_predict_mlp_simple(s, outdoor, blocks, origins, mode, 1, valid=valid, max_epochs=5),
        }
        for name, run in runs.items():
            a, b = run(garbage), run(nan)
            assert np.isfinite(a).all() and np.array_equal(a, b), (name, mode)


def test_an_all_usable_mask_changes_nothing_in_any_baseline():
    series, outdoor, stamps, blocks, _, origins = series_world()
    ones = np.ones(len(series), dtype=bool)
    for mode in ("one_step", "day_ahead"):
        pairs = [
            (persistence(series, origins, mode), persistence(series, origins, mode, valid=ones)),
            (fit_predict_lightgbm(series, outdoor, stamps, blocks, origins, mode, 1), fit_predict_lightgbm(series, outdoor, stamps, blocks, origins, mode, 1, valid=ones)),
            (fit_predict_dlinear(series, blocks, origins, mode, 1, params={"epochs": 2}), fit_predict_dlinear(series, blocks, origins, mode, 1, params={"epochs": 2}, valid=ones)),
            (fit_predict_mlp_simple(series, outdoor, blocks, origins, mode, 1, max_epochs=5), fit_predict_mlp_simple(series, outdoor, blocks, origins, mode, 1, valid=ones, max_epochs=5)),
        ]
        for a, b in pairs:
            assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_a_masked_lag_does_not_read_the_first_target_hour():
    """The hour before an origin is masked and so is the one 24 h before it: its filled value must come from the past
    (a right-hand anchor would be the first target hour, a leak)."""
    series, outdoor, stamps, blocks, _, origins = series_world()
    o = int(origins[0])
    valid = np.ones(len(series), dtype=bool)
    valid[[o - 1, o - 25]] = False
    changed = series.copy()
    changed[o] += 100.0  # the first target hour
    a = persistence(series, [o], "one_step", valid=valid)
    b = persistence(changed, [o], "one_step", valid=valid)
    assert a[0, 0] == b[0, 0] == series[o - 2]


# ---- S36 B3: below 20 test origins every verdict reads 'descriptive' ----

def test_below_twenty_test_origins_the_h1_verdict_is_descriptive_and_the_rows_stay(e2):
    assert e2["descriptive_only"] is True
    assert e2["h1"] == {"always_conditioned": "descriptive"}
    assert e2["regime_significance"] and all(r["p_value"] is not None for r in e2["regime_significance"])  # the p-values stay as rows
    assert e2["significance"]


def test_at_twenty_or_more_test_origins_the_h1_verdict_is_a_verdict(bundle, monkeypatch):
    from pi5rc_Benchmark import experiments

    campaign, extras = bundle
    monkeypatch.setattr(experiments, "DESCRIPTIVE_BELOW", 1)
    record = run_forecast_experiment(campaign, None, "day_ahead", baselines=("persistence",), public=extras, **TINY)
    assert record["descriptive_only"] is False
    assert record["h1"]["always_conditioned"] in {"supported", "not supported", "inconclusive"}
