"""E7 on one public case as ONE always-conditioned group 'S' (odd/tasks/public-level.md, S25, S27, S28, S31).

Everything here is synthetic (a heating world from simulate() with a mask, a segment gap and a planted residual that
depends on the LOCAL hour of day): no data folder."""

from zoneinfo import ZoneInfo

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from pi5rc.corrector import fit_group_corrector
from pi5rc.corrector_ref import GATE_TOLERANCE, build_features
from pi5rc.forecast import group_model, make_parameters
from pi5rc.simulate import simulate
from pi5rc_Benchmark.data_public import PublicCase
from pi5rc_Benchmark.experiment_e3 import contrast_values
from pi5rc_Benchmark.experiment_e7 import fit_corrector_usable, run_e7, train_physics, window_features
from pi5rc_Benchmark.experiments import measured_windows
from pi5rc_Benchmark.public_campaign import local_clock, to_campaign
from pi5rc_Benchmark.stats import dm_hln, gw_test

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
FIT = {"mu_grid": (1e-3,), "max_nfev": 15}
TINY = {"seeds": (42,), "repetitions": 1, "fit_kwargs": FIT, "corrector_kwargs": {"max_epochs": 150}, "baselines": ("persistence",),
        "bootstrap_repetitions": 50, "workers": 1}
EVENING = (np.arange(24) >= 17) & (np.arange(24) <= 21)


def synthetic_case(dataset="annex71", test_days=10, residual=0.4, start="2019-01-01T00", outdoor_shift=0.0):
    """Heating world, 40 train days, 10 validation days, `test_days` test days; scattered masked hours in the training block,
    a 30-hour masked run and a segment break in the test block. The residual adds `residual` times the mean energy to the
    LOCAL evening hours (17 to 21): the physics cannot represent it, a corrector reading the local hour can."""
    n = 24 * (50 + test_days)
    rng = np.random.default_rng(5)
    t = np.arange(n)
    outdoor = np.clip(5 + 3.5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.3, n), 0.0, 10.0)
    occ = np.ones(n)
    sim = simulate(make_parameters(TRUE), outdoor, occ, occ.astype(bool), initial_mass=20.0, air_fraction=0.5, occupied=21.0, setback=21.0,
                   capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=11, noise_std=0.0)
    utc = np.datetime64(start, "h") + t.astype("timedelta64[h]")
    local = local_clock(utc, dataset)
    local_hour = (local - local.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    load = sim.energy * (1 + 0.02 * rng.normal(size=n)) + residual * sim.energy.mean() * EVENING[local_hour]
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
    segment[test0 + 24 * 8 + 3 :] = 1
    blocks = {"train": slice(0, 960), "validation": slice(960, 1200), "test": slice(1200, n)}
    mode = np.full(n, "heating", dtype="<U7")
    if dataset == "nzertf":
        third = (t - test0) // (24 * max(test_days // 3, 1))
        mode = np.where(t < test0, "heating", np.array(["heating", "cooling", "other"])[np.clip(third, 0, 2)]).astype("<U7")
    return PublicCase(
        dataset=dataset, case="N2" if dataset == "annex71" else "Y1", timestamps=utc, load=load, outdoor=outdoor_case,
        setpoint=np.full(n, 21.0), mask=mask, mode=mode, aux=np.zeros(n), segment=segment, blocks=blocks, row_offset=0, csv_rows=n,
    )


@pytest.fixture(scope="module")
def planted():
    campaign, extras = to_campaign(synthetic_case())
    return campaign, extras, run_e7(campaign, None, public=extras, **TINY)


@pytest.fixture(scope="module")
def plain():
    campaign, extras = to_campaign(synthetic_case(residual=0.0))
    return campaign, extras, run_e7(campaign, None, public=extras, **TINY)


# ---- the local clock ----

def test_annex71_local_clock_is_cet_one_hour_ahead_of_utc():
    campaign, extras = to_campaign(synthetic_case("annex71"))
    utc_hour = (campaign.timestamps - campaign.timestamps.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    assert np.array_equal(extras["local_hour"], (utc_hour + 1) % 24)


def test_nzertf_local_clock_follows_us_eastern_daylight_saving_and_differs_from_utc_across_it():
    campaign, extras = to_campaign(synthetic_case("nzertf", test_days=12, start="2014-02-20T00", outdoor_shift=22.0))
    ny = ZoneInfo("America/New_York")
    utc = campaign.timestamps.astype("datetime64[h]").astype(object)
    expected = np.array([d.replace(tzinfo=__import__("datetime").timezone.utc).astimezone(ny).hour for d in utc])
    assert np.array_equal(extras["local_hour"], expected)
    utc_hour = (campaign.timestamps - campaign.timestamps.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    shift = (utc_hour - extras["local_hour"]) % 24
    assert set(np.unique(shift)) == {4, 5}  # the offset changes inside the case: five hours in standard time, four in daylight time
    assert shift[0] == 5 and shift[-1] == 4


def test_the_hour_features_read_the_local_clock_not_the_utc_one():
    campaign, extras = to_campaign(synthetic_case("nzertf", test_days=12, start="2014-02-20T00", outdoor_shift=22.0))
    occ = np.ones(len(campaign.timestamps))
    theta = np.array(TRUE)
    psi = (0.8, 0.1, 0.0, 0.0)
    origin = extras["origins"]["test"][0]
    x_local, _ = window_features(theta, psi, campaign, occ, 0.0, origin, clock=extras["local_timestamps"])
    x_utc, _ = window_features(theta, psi, campaign, occ, 0.0, origin)
    hours = extras["local_hour"][origin : origin + 24]
    assert np.allclose(x_local[:, 1], np.sin(2 * np.pi * hours / 24)) and np.allclose(x_local[:, 2], np.cos(2 * np.pi * hours / 24))
    assert not np.allclose(x_local[:, 1], x_utc[:, 1])


# ---- the frozen physics carries the heating mode, the setpoint and the COP ----

def test_train_physics_and_window_features_pass_mode_cop_and_setpoint_to_group_model():
    campaign, extras = to_campaign(synthetic_case())
    occ = np.ones(len(campaign.timestamps))
    theta, psi = np.array(TRUE), (0.8, 0.1, 0.0, 0.0)
    options = {"mode": "heating", "cop0": 2.0, "setpoint": extras["setpoint"] + 3.0}
    run = train_physics(theta, psi, campaign, occ, 0.0, 500, physics=options)
    ref = group_model(theta, psi, campaign.outdoor[:500], occ[:500], auxiliary=0.0, mode="heating", cop0=2.0, setpoint=options["setpoint"][:500])
    plain = group_model(theta, psi, campaign.outdoor[:500], occ[:500], auxiliary=0.0)
    assert np.array_equal(run["energy"], ref["energy"]) and not np.allclose(run["energy"], plain["energy"])
    origin = extras["origins"]["test"][0]
    _, energy = window_features(theta, psi, campaign, occ, 0.0, origin, physics=options)
    whole = group_model(theta, psi, campaign.outdoor[origin - 168 : origin + 24], occ[origin - 168 : origin + 24], auxiliary=0.0,
                        mode="heating", cop0=2.0, setpoint=options["setpoint"][origin - 168 : origin + 24])
    assert np.array_equal(energy, whole["energy"][168:])


# ---- the corrector on usable hours only ----

def test_the_bound_is_beta_times_the_mean_of_the_usable_training_hours_and_masked_values_are_never_read():
    campaign, extras = to_campaign(synthetic_case())
    measured, valid = campaign.groups["S"], extras["valid"]
    n = len(measured)
    rng = np.random.default_rng(1)
    features = rng.normal(size=(n, 12))
    physics = np.nan_to_num(measured, nan=0.0) * 0.9
    end = campaign.blocks["validation"].stop
    a = fit_corrector_usable(physics[:end], measured[:end], features[:end], campaign.blocks, valid[:end], seed=3, max_epochs=20)
    train = campaign.blocks["train"]
    assert a["s"] == pytest.approx(0.25 * measured[train][valid[train]].mean())
    assert a["s"] != pytest.approx(0.25 * np.nan_to_num(measured[train], nan=0.0).mean())  # the masked zeros would lower it
    poisoned = np.where(valid, measured, 1e9)  # a value in a masked hour changes nothing
    poisoned_physics = np.where(valid, physics, -1e9)
    b = fit_corrector_usable(poisoned_physics[:end], poisoned[:end], features[:end], campaign.blocks, valid[:end], seed=3, max_epochs=20)
    assert b["s"] == a["s"] and b["delta"] == a["delta"] and b["kept"] == a["kept"]
    assert b["nrmse_physics_validation"] == a["nrmse_physics_validation"]
    for (w1, b1), (w2, b2) in zip(a["weights"], b["weights"]):
        assert np.array_equal(w1, w2) and np.array_equal(b1, b2)


def test_with_every_hour_usable_the_masked_fit_is_the_campus_fit():
    campaign, _ = to_campaign(synthetic_case())
    measured = np.nan_to_num(campaign.groups["S"], nan=1.0)
    rng = np.random.default_rng(2)
    features, physics = rng.normal(size=(len(measured), 12)), measured * 0.8
    end = campaign.blocks["validation"].stop
    a = fit_corrector_usable(physics[:end], measured[:end], features[:end], campaign.blocks, np.ones(end, dtype=bool), seed=4, max_epochs=20)
    b = fit_group_corrector(physics[:end], measured[:end], features[:end], campaign.blocks, seed=4, max_epochs=20)
    assert a["s"] == b["s"] and a["kept"] == b["kept"] and a["nrmse_hybrid_validation"] == b["nrmse_hybrid_validation"]


# ---- E7 on one group ----

def test_a_planted_hour_of_day_residual_keeps_the_corrector_and_lowers_the_physics_error(planted):
    _, _, record = planted
    assert record["per_group"]["S"]["gate_kept_fraction"] == 1.0
    nr = record["per_group"]["S"]["nrmse"]
    assert nr["physics"] - nr["hybrid"] > GATE_TOLERANCE and nr["hybrid"] < nr["blackbox"] * 1.5
    assert record["gain_pp"] == pytest.approx(nr["physics"] - nr["hybrid"]) and record["gate_discarded_everywhere"] is False
    assert set(record["verdict"]) == {"S"} and set(record["contrasts_by_group"]) == {"S"}
    assert record["verdict"]["S"] == "descriptive"  # 9 or fewer test origins: below 20, every verdict is descriptive (S36 B3)


def test_with_no_residual_the_gate_discards_the_corrector_and_the_hybrid_equals_the_physics(plain):
    _, _, record = plain
    assert record["per_group"]["S"]["gate_kept_fraction"] == 0.0 and record["gate_discarded_everywhere"] is True
    assert np.array_equal(record["draws_by_arm"]["hybrid"]["S"], record["draws_by_arm"]["physics"]["S"])
    assert record["verdict"] == {"S": "descriptive"} and record["per_group"]["S"]["hours_at_bound_fraction"] == 0.0


def test_scores_use_only_the_valid_origins_and_no_masked_hour_enters_a_target(planted):
    campaign, extras, record = planted
    origins = np.asarray(record["origins"])
    assert np.array_equal(origins, extras["origins"]["test"])
    assert all(extras["valid"][o : o + 24].all() for o in origins) and len(origins) < 10
    for arm, per_group in record["draws_by_arm"].items():
        assert per_group["S"].shape == (1, len(origins), 24) and np.isfinite(per_group["S"]).all(), arm
    for arm in ("physics", "hybrid", "blackbox", "persistence"):
        assert np.isfinite(record["scores"][arm]["pooled"])
    assert "profile_cubic" not in record["draws_by_arm"] and "H7c" not in record["contrasts_by_group"]["S"]
    assert set(record["draws_by_arm"]) == {"physics", "hybrid", "blackbox", "persistence"}


def test_the_record_carries_the_origin_counts_usable_hours_and_the_descriptive_flag(planted):
    _, extras, record = planted
    assert record["descriptive_only"] is True
    pub = record["public"]
    assert pub["origin_counts"] == {b: len(o) for b, o in extras["origins"].items()} and pub["groups"] == ["S"]
    assert pub["usable_hours"] == extras["usable_hours"] and "by_mode" not in record


def test_with_twenty_or_more_test_origins_the_tests_are_not_descriptive():
    campaign, extras = to_campaign(synthetic_case(test_days=40))
    assert len(extras["origins"]["test"]) >= 20
    record = run_e7(campaign, None, public=extras, **{**TINY, "corrector_kwargs": {"max_epochs": 20}})
    assert record["descriptive_only"] is False
    assert set(record["verdict"].values()) <= {"supported", "partially supported", "not supported", "inconclusive"}  # a real verdict again
    assert record["verdict_pooled_v08"] in {"supported", "partially supported", "not supported", "inconclusive"}
    assert isinstance(record["H7a"], bool) and isinstance(record["H7b"], bool)


def test_an_nzertf_case_reports_the_score_per_mode_label_next_to_the_pooled_one():
    campaign, extras = to_campaign(synthetic_case("nzertf", test_days=40, start="2014-02-20T00", outdoor_shift=22.0))
    record = run_e7(campaign, None, public=extras, **{**TINY, "corrector_kwargs": {"max_epochs": 20}})
    assert set(record["by_mode"]) <= {"heating", "cooling", "other"} and len(record["by_mode"]) >= 2
    assert sum(v["origins"] for v in record["by_mode"].values()) == len(record["origins"])
    assert all({"physics", "hybrid", "blackbox"} <= set(v["scores"]) for v in record["by_mode"].values())
    assert np.isfinite(record["scores"]["hybrid"]["pooled"])


def test_the_reference_arms_and_the_comparison_table_are_refused_on_masked_data():
    campaign, extras = to_campaign(synthetic_case())
    with pytest.raises(ValueError, match="masked data"):
        run_e7(campaign, None, public=extras, reference_arms=("profile_cubic",), **TINY)
    with pytest.raises(ValueError, match="comparison"):
        run_e7(campaign, None, public=extras, comparison={"truth": {}}, **TINY)


# ---- S36 B2: E7.a with Giacomini-White at the public levels, Diebold-Mariano descriptive ----

def test_e7a_is_tested_with_giacomini_white_on_the_per_origin_differential_and_dm_is_a_descriptive_row(planted):
    campaign, _, record = planted
    d = contrast_values(record["draws_by_arm"]["hybrid"]["S"], record["draws_by_arm"]["physics"]["S"],
                        measured_windows(campaign.groups["S"], np.asarray(record["origins"])))
    gw, (stat, p) = gw_test(d, 1, instrument="constant", window="fixed"), dm_hln(d, 1)
    for row in (record["contrasts"]["H7a"], record["contrasts_by_group"]["S"]["H7a"]):
        assert row["test"] == "giacomini-white" and row["statistic"] == gw["statistic"] and row["p_value"] == gw["p_value"]
        assert row["dm_descriptive"] == {"statistic": stat, "p_value": p}
        assert row["mean_differential"] == pytest.approx(float(d.mean())) and len(row["interval"]) == 2
    # E7.b stays the Diebold-Mariano test, and the Holm family is the GW p-value of E7.a with the DM p-value of E7.b
    b = record["contrasts"]["H7b"]
    assert "test" not in b and "dm_descriptive" not in b
    assert record["contrasts"]["H7a"]["adjusted_p"] is not None and record["contrasts"]["H7b"]["adjusted_p"] is not None


def test_a_descriptive_case_keeps_its_p_values_as_rows_but_no_verdict_and_no_criterion_flags(planted):
    _, _, record = planted
    assert record["descriptive_only"] is True
    assert record["verdict"] == {"S": "descriptive"} and record["verdict_pooled_v08"] == "descriptive"
    assert record["H7a"] is None and record["H7b"] is None
    assert record["contrasts"]["H7a"]["p_value"] is not None and record["contrasts"]["H7b"]["p_value"] is not None
