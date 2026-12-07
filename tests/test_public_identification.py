"""Identification at Annex 71 (odd/tasks/public-level.md, S20(c), S32): the effective-conductance criterion with a
block-bootstrap interval, the diagnostics without a threshold, the sensitivity windows. Synthetic tests need no data."""

import numpy as np
import pytest

from pi5rc.effective import effective_conductance
from pi5rc.fit_real import MU_GRID
from pi5rc.forecast import make_parameters
from pi5rc.loss_prior import time_constant
from pi5rc.simulate import simulate
from pi5rc_Benchmark.data_loader import Campaign
from pi5rc_Benchmark.public_identification import identify_annex71, identify_case

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
SET = 21.0
TRUE_G_W = 1000.0 * effective_conductance(make_parameters(TRUE))
FAST = dict(mu_grid=(1e-4, 1e-2), repetitions=4, block_days=2, seed=7, workers=1)


def synthetic(n_train=24 * 36, n_val=24 * 8, n_test=24 * 8, mask_days=(5, 20), scattered=True):
    """One heating house from simulate() with known G_eff, a per-hour setpoint, and a mask inside the training block."""
    n = n_train + n_val + n_test
    rng = np.random.default_rng(5)
    t = np.arange(n)
    outdoor = 5 + 3.5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / (24 * 7)) + rng.normal(0, 0.3, n)
    outdoor = np.clip(outdoor, 0.0, 10.0)
    occ = np.ones(n)
    sim = simulate(make_parameters(TRUE), outdoor, occ, occ.astype(bool), initial_mass=20.0, air_fraction=0.5, occupied=SET,
                   setback=SET, capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=11, noise_std=0.0)
    load = sim.energy.copy()
    valid = np.ones(n, dtype=bool)
    for d in mask_days:
        valid[24 * d : 24 * (d + 1)] = False
    if scattered:
        valid[rng.choice(n_train, 40, replace=False)] = False
    load[~valid] = np.nan
    blocks = {"train": slice(0, n_train), "validation": slice(n_train, n_train + n_val), "test": slice(n_train + n_val, n)}
    campaign = Campaign(timestamps=np.arange(n).astype("datetime64[h]"), groups={"S": load}, outdoor=outdoor,
                        outdoor_source=np.full(n, "measured"), blocks=blocks, splits={})
    extras = {"setpoint": np.full(n, SET), "valid": valid, "physics": {"mode": "heating", "cop0": 1.0}, "groups": ("S",)}
    return campaign, extras


def keys_of(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from keys_of(v)


@pytest.fixture(scope="module")
def at_truth():
    campaign, extras = synthetic()
    return identify_case(campaign, extras, case_name="N2", reference_w_per_k=TRUE_G_W, **FAST)


def test_recovers_the_effective_conductance_and_is_supported_when_the_reference_is_the_truth(at_truth):
    assert at_truth["relative_error"] <= 0.25
    assert at_truth["g_eff_w_per_k"] == pytest.approx(TRUE_G_W, rel=0.25)
    assert at_truth["within_tolerance_point"] is True
    assert at_truth["verdict"] == "supported"


def test_not_supported_when_the_reference_is_twice_the_truth():
    campaign, extras = synthetic()
    record = identify_case(campaign, extras, case_name="N2", reference_w_per_k=2 * TRUE_G_W, **FAST)
    assert record["relative_error"] == pytest.approx(0.5, abs=0.2)
    assert record["within_tolerance_point"] is False
    assert record["verdict"] == "not supported"


def test_inconclusive_when_the_usable_training_hours_are_below_the_minimum():
    campaign, extras = synthetic()
    valid = extras["valid"].copy()
    valid[: campaign.blocks["train"].stop - 10] = False  # 10 usable training hours left
    record = identify_case(campaign, {**extras, "valid": valid}, case_name="N2", reference_w_per_k=TRUE_G_W, **FAST)
    assert record["verdict"] == "inconclusive"
    assert record["usable_training_hours"] == int(valid[campaign.blocks["train"]].sum()) <= 10
    assert "usable" in record["verdict_reason"]
    assert record["g_eff_w_per_k"] is None


def test_inconclusive_when_a_conductance_parameter_is_at_its_bound(monkeypatch):
    import pi5rc_Benchmark.public_identification as mod

    real = mod.fit_group

    def pinned(*a, **k):
        fit = real(*a, **k)
        return {**fit, "at_bound": ["h_em", "c_m"]}

    monkeypatch.setattr(mod, "fit_group", pinned)
    campaign, extras = synthetic()
    record = identify_case(campaign, extras, case_name="N2", reference_w_per_k=TRUE_G_W, **{**FAST, "repetitions": 2})
    assert record["verdict"] == "inconclusive"
    assert record["conductances_at_bound"] == ["h_em"]


def test_the_bootstrap_record_states_its_design(at_truth):
    b = at_truth["bootstrap"]
    assert b["unit"] == "days" and b["block_days"] == 2 and b["repetitions"] == 4 and b["seed"] == 7
    assert b["successful"] + b["failed"] == 4
    assert len(b["interval_g_eff_w_per_k"]) == 2 and b["interval_g_eff_w_per_k"][0] <= b["interval_g_eff_w_per_k"][1]
    assert len(b["interval_relative_error"]) == 2
    assert b["alpha"] == 0.05 and "mask" in b["resampling"]
    assert at_truth["reference"]["g_eff_w_per_k"] == pytest.approx(TRUE_G_W)
    assert at_truth["reference"]["tolerance"] == 0.25


def test_the_bootstrap_is_deterministic_in_its_seed(at_truth):
    campaign, extras = synthetic()
    again = identify_case(campaign, extras, case_name="N2", reference_w_per_k=TRUE_G_W, **FAST)
    assert again["bootstrap"]["interval_g_eff_w_per_k"] == at_truth["bootstrap"]["interval_g_eff_w_per_k"]
    assert again["g_eff_w_per_k"] == at_truth["g_eff_w_per_k"]


def test_the_bootstrap_never_touches_the_inputs():
    campaign, extras = synthetic()
    before = (campaign.groups["S"].copy(), extras["valid"].copy(), extras["setpoint"].copy())
    identify_case(campaign, extras, case_name="N2", reference_w_per_k=TRUE_G_W, **{**FAST, "repetitions": 2})
    assert np.array_equal(campaign.groups["S"], before[0], equal_nan=True)
    assert np.array_equal(extras["valid"], before[1]) and np.array_equal(extras["setpoint"], before[2])


def test_diagnostics_are_never_gate_like(at_truth):
    d = at_truth["diagnostics"]
    p = make_parameters(at_truth["theta"])
    assert d["c_m_kwh_per_k"] == pytest.approx(p.c_m)
    assert d["tau_h"] == pytest.approx(time_constant(p))
    assert d["c_m_reference_kwh_per_k"] == 17.8 and d["c_m_reference_band_kwh_per_k"] == pytest.approx([17.8 * 0.7, 17.8 * 1.3])
    assert d["tau_reference_h"] == pytest.approx(17.8 / (TRUE_G_W / 1000.0))
    assert isinstance(d["c_m_at_bound"], bool) and d["selected_mu"] in FAST["mu_grid"]
    assert "centred on 4.5 h" in d["expectation"] and "disagreement is expected" in d["expectation"]
    forbidden = ("verdict", "within", "supported", "pass", "gate", "tolerance")
    assert not [k for k in keys_of(d) if any(f in k.lower() for f in forbidden)]


def test_sensitivity_windows_are_reported_beside_the_interval(at_truth):
    s = at_truth["sensitivity"]
    assert set(s["windows"]) == {"first_80", "last_80", "central_80"}
    assert s["windows"]["first_80"]["usable"] is True and s["windows"]["first_80"]["g_eff_w_per_k"] > 0
    values = [w["g_eff_w_per_k"] for w in s["windows"].values() if w["usable"]]
    assert s["range_g_eff_w_per_k"] == [min(values), max(values)]
    assert "interval_g_eff_w_per_k" in at_truth["bootstrap"]  # beside, not instead of


def test_an_unusable_window_is_marked_and_left_out_of_the_range():
    campaign, extras = synthetic()
    valid = extras["valid"].copy()
    train = campaign.blocks["train"]
    valid[train.start + int(0.2 * (train.stop - train.start)) : train.stop] = False  # only the first 20 per cent of the block is usable
    record = identify_case(campaign, {**extras, "valid": valid}, case_name="N2", reference_w_per_k=TRUE_G_W,
                           min_usable_hours=24, **{**FAST, "repetitions": 2})
    windows = record["sensitivity"]["windows"]
    assert windows["last_80"]["usable"] is False and windows["last_80"]["g_eff_w_per_k"] is None


def test_o5_is_flagged_as_the_extended_segment_only(at_truth):
    campaign, extras = synthetic()
    o5 = identify_case(campaign, extras, case_name="O5", reference_w_per_k=TRUE_G_W, **{**FAST, "repetitions": 2})
    assert o5["scope"]["extended_segment_only"] is True and "coheating" in o5["scope"]["note"]
    assert at_truth["scope"]["extended_segment_only"] is False


def test_the_default_grid_is_the_full_grid():
    import inspect

    assert inspect.signature(identify_annex71).parameters["mu_grid"].default == MU_GRID
    assert inspect.signature(identify_case).parameters["mu_grid"].default == MU_GRID


@pytest.mark.parametrize("case", ["Y1", "Y2"])
def test_nzertf_has_no_identification_criterion(case):
    with pytest.raises(ValueError, match=r"S20\(b\)"):
        identify_annex71(case, datasets_root="/nonexistent")


def test_an_unknown_case_is_refused():
    with pytest.raises(ValueError, match="N2.*O5"):
        identify_annex71("Z9", datasets_root="/nonexistent")


# ---- S36 m3 and m1 ----

def test_the_minimum_of_usable_training_hours_is_the_protocols_24():
    import inspect

    import pi5rc_Benchmark.public_identification as mod

    assert mod.MIN_USABLE_TRAIN_HOURS == 24
    assert inspect.signature(identify_case).parameters["min_usable_hours"].default == 24


def test_a_training_block_with_24_to_335_usable_hours_is_identified_not_refused():
    campaign, extras = synthetic()
    valid = extras["valid"].copy()
    train = campaign.blocks["train"]
    valid[train.start : train.stop - 24 * 14] = False  # a few days of usable training hours: more than 24, far fewer than 336
    usable = int(valid[train].sum())
    assert 24 <= usable < 336
    record = identify_case(campaign, {**extras, "valid": valid}, case_name="N2", reference_w_per_k=TRUE_G_W, **{**FAST, "repetitions": 2})
    assert record["usable_training_hours"] == usable and record["min_usable_hours"] == 24
    assert "below the minimum" not in record.get("verdict_reason", "")


def test_the_record_names_protocol_v17():
    campaign, extras = synthetic()
    record = identify_case(campaign, extras, case_name="N2", reference_w_per_k=TRUE_G_W, **{**FAST, "repetitions": 2})
    assert "protocol v17" in record["reference"]["source"] and "v13" not in record["reference"]["source"]
    from pathlib import Path

    import pi5rc_Benchmark.public_identification as mod

    assert "v13" not in Path(mod.__file__).read_text(encoding="utf-8")
