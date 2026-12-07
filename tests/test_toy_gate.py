"""Toy gate runner of protocol v11 (level T): thresholds with their intervals, T0 confirms / T1 refutes / T2 inside its
limit, undefined statistics propagate as inconclusive, exact threshold edges, the new E3/E6 parameters keep their
defaults, and the poc wiring (world variant, E0, E8.c, MLP arm, Results/toy-gate). Tiny synthetic records; no fits
except two end-to-end smokes on the toy campaign at minimal size."""

import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pi5rc_Benchmark import experiment_e3, experiment_e6, poc, toy_gate
from pi5rc_Benchmark.stats import equivalence_dm, gw_test

REAL_PRODUCT = Path(__file__).parents[1] / "pi5rc"
DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
GROUPS = ("S", "A", "C", "L")
N = 48
WAVE = np.sin(np.arange(N) * 1.3)  # a deterministic zero-mean wiggle: a defined variance, mean about 0


def negative(scale=1.0):
    """A differential clearly below zero (the left arm is better), with a defined variance."""
    return [float(x) for x in -scale + 0.1 * WAVE]


def flat(margin=1.0):
    """A differential inside the equivalence margin (no effect)."""
    return {"differential": [float(0.01 * x) for x in WAVE], "margin": margin}


def e8c(error=0.05, interval=(0.01, 0.1)):
    return {"groups": {g: {"mean_error": error, "interval": list(interval), "fit_failed": False, "state": "within"} for g in GROUPS}}


def contrast(gain, adjusted=0.001, interval=(-5.0, -1.0)):
    return {"gain_pp": gain, "adjusted_p": adjusted, "p_value": adjusted, "interval": list(interval), "mean_differential": -1.0}


def e3(gain_a=3.0, gain_c=2.0, series=None):
    record = {"contrasts": {"H3a": contrast(gain_a), "H3c": contrast(gain_c)}}
    if series is not None:
        record["gate_series"] = {"H3a": series}
    return record


def e6(zero=1.0, eta=0.5, growth=0.2, holds=True, interval=(-0.6, -0.4), measurable=True, per_group=None):
    """An E6 record. By default every group has the same band errors (`zero`, `eta`); `per_group` maps a group to its
    (zero, eta) pair, or to None for a group with no measurable band (no used periods, NaN errors)."""
    per_group = {g: (zero, eta) for g in GROUPS} | (per_group or {})
    nan = float("nan")
    pair = {g: (nan, nan) if v is None else v for g, v in per_group.items()}
    used = lambda g: [24] if measurable and per_group[g] is not None else []
    return {"arms": {"eta": {"band_error": eta, "band_error_by_group": {g: pair[g][1] for g in GROUPS}, "nrmse": 10.0},
                     "eta_zero": {"band_error": zero, "band_error_by_group": {g: pair[g][0] for g in GROUPS}, "nrmse": 10.0}},
            "selected_eta": {g: [0.1, 0.1] for g in GROUPS},
            "H6a": {"interval": list(interval)}, "H6b": {"difference_pp": growth, "holds": holds},
            "band_detail": {arm: {g: {"used_periods": used(g)} for g in GROUPS} for arm in ("eta", "eta_zero")}}


def e7(gain=2.0, series=None, h7b=None):
    return {"gain_pp": gain, "contrasts": {"H7a": contrast(gain), "H7b": h7b or contrast(3.0)},
            "gate_series": {"H7a": {"differential": series if series is not None else negative(), "margin": 1.0}}}


def e0(verdict):
    return {g: {"verdict": verdict} for g in ("S", "A", "C", "L")}


def records():
    """T0a confirms, T0b has H4a partially confirmed and H5 confirmed, every T1 control refutes, T2 inside its limit (its recovery of a 1 pp gap is a diagnostic only)."""
    return {
        "T0a": {"e8c": e8c(), "e3": e3()},
        "T0b": {"e6": e6(), "e7": e7()},
        "T1_no_temperature": {"e0": e0("gate failed"), "e3": e3(0.1, series=flat())},
        "T1_no_spectral": {"e6": e6(zero=1.0, eta=1.0, growth=0.0, holds=True, interval=(-0.02, 0.03))},
        "T1_no_residual": {"e7": e7(gain=0.1, series=[float(0.01 * x) for x in WAVE], h7b=contrast(0.0, adjusted=0.6, interval=(-1.0, 1.0)))},
        "T2": {"e8c": e8c(0.25), "e7": e7(gain=1.0), "mismatch_gap": {"mean": 1.0, "per_group": {g: 1.0 for g in GROUPS}}},
    }


def verdicts(result):
    return ({k: v["verdict"] for k, v in result["hypotheses"].items()},
            {n: {k: v["verdict"] for k, v in c.items()} for n, c in result["controls"].items()},
            {k: v["verdict"] for k, v in result["t2"].items()})


# --- the gate rule ---------------------------------------------------------------------------------------------------

def test_gate_passes_when_t0_confirms_t1_refutes_and_t2_is_within_its_limit():
    result = toy_gate.evaluate_gate(records())
    t0, t1, t2 = verdicts(result)
    assert set(t0) == {"H3a", "H1", "H2a", "H4a", "H5"} and t0["H4a"] == "partially confirmed"  # S16: H4a cannot exceed partial support
    assert {v for k, v in t0.items() if k != "H4a"} == {"confirmed"}
    assert t1 == {"T1a_no_temperature": {"E0": "refuted", "H1": "refuted"}, "T1b_no_spectral": {"H4a": "refuted"}, "T1c_no_residual": {"H5": "refuted"}}
    assert t2 == {"tau": "within limit"}  # the recovery is a diagnostic, not a judgement of the rule
    assert result["gate"]["verdict"] == "pass" and result["gate"]["reasons"] == []
    assert result["diagnostic"]["T2"]["recovery"]["removed_fraction"] == 1.0
    assert not result["gate"]["physical_reading_withdrawn"]


def test_every_hypothesis_row_carries_an_interval_and_the_record_is_json_with_its_exact_inputs():
    result = toy_gate.evaluate_gate(records())
    for row in result["hypotheses"].values():
        assert "interval" in row and row["evidence"]
    assert result["hypotheses"]["H3a"]["interval"]["S"] == [0.01, 0.1]
    assert result["hypotheses"]["H1"]["interval"] == [-5.0, -1.0]
    assert result["hypotheses"]["H5"]["evidence"]["gw_H7a"]["p_value"] < 0.05  # Giacomini-White for E7.a, DM descriptive beside it
    assert result["hypotheses"]["H5"]["evidence"]["dm_descriptive_H7a"]["gain_pp"] == 2.0
    again = json.loads(json.dumps(result))
    assert again["inputs"]["thresholds"]["tau_error"] == 0.15 and again["inputs"]["thresholds"]["tau_limit_t2"] == 0.30
    assert set(again["inputs"]["records_sha256"]) == set(records())
    changed = records()
    changed["T0a"]["e8c"] = e8c(0.06)
    assert toy_gate.evaluate_gate(changed)["inputs"]["records_sha256"]["T0a"]["e8c"] != again["inputs"]["records_sha256"]["T0a"]["e8c"]


@pytest.mark.parametrize("world,name,record", [
    ("T1_no_residual", "e7", e7(gain=2.0)),  # the correction "works" with nothing to learn
    ("T1_no_spectral", "e6", e6(growth=0.1)),  # the band error falls although no band exists
    ("T1_no_temperature", "e3", e3(3.0, series=flat())),  # the structural solve beats the free head without temperature
    ("T1_no_temperature", "e0", e0("gate passed")),  # E0 passes although the temperature carries nothing
])
def test_gate_fails_when_a_negative_control_confirms_its_hypothesis(world, name, record):
    recs = records()
    recs[world][name] = record
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["verdict"] == "fail" and result["gate"]["parts"]["T1"] == "fail"
    assert any("confirmed" in r and r.startswith("T1") for r in result["gate"]["reasons"])


def test_gate_fails_when_t0_does_not_confirm():
    recs = records()
    recs["T0a"]["e3"] = e3(0.4)
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H1"]["verdict"] == "not confirmed"
    assert result["gate"]["verdict"] == "fail" and result["gate"]["parts"]["T0a"] == "fail" and result["gate"]["parts"]["T1"] == "pass"
    assert result["gate"]["parts"]["T0b"] == "pass"


def test_gate_fails_when_t0b_does_not_confirm_its_hypotheses_even_if_t0a_does():
    recs = records()
    recs["T0b"]["e7"] = e7(gain=0.4)
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H5"]["verdict"] == "not confirmed"
    assert result["gate"]["verdict"] == "fail" and result["gate"]["parts"] == {"T0a": "pass", "T0b": "fail", "T1": "pass", "T2": "pass"}
    recs = records()
    recs["T0b"]["e6"] = e6(zero=1.0, eta=1.0)
    assert toy_gate.evaluate_gate(recs)["hypotheses"]["H4a"]["verdict"] == "not confirmed"


def test_each_hypothesis_is_read_from_its_own_world_and_the_record_says_which():
    result = toy_gate.evaluate_gate(records())
    assert {k: v["world"] for k, v in result["hypotheses"].items()} == {"H3a": "T0a", "H1": "T0a", "H2a": "T0a", "H4a": "T0b", "H5": "T0b"}
    assert {n: {k: v["world"] for k, v in c.items()} for n, c in result["controls"].items()} == {
        "T1a_no_temperature": {"E0": "T1_no_temperature", "H1": "T1_no_temperature"}, "T1b_no_spectral": {"H4a": "T1_no_spectral"}, "T1c_no_residual": {"H5": "T1_no_residual"}}
    assert {k: v["world"] for k, v in result["t2"].items()} == {"tau": "T2"}
    # a record in the wrong world is not read: H1 does not come from T0b, H5 does not come from T0a
    swapped = records()
    swapped["T0b"]["e3"], swapped["T0a"]["e7"] = e3(0.0), e7(gain=0.0)
    assert toy_gate.evaluate_gate(swapped)["gate"]["verdict"] == "pass"
    missing = records()
    del missing["T0b"]
    result = toy_gate.evaluate_gate(missing)
    assert result["hypotheses"]["H4a"]["verdict"] == "inconclusive" and result["hypotheses"]["H5"]["verdict"] == "inconclusive"
    assert result["hypotheses"]["H1"]["verdict"] == "confirmed" and result["gate"]["verdict"] == "inconclusive"


def test_gate_fails_and_withdraws_the_physical_reading_when_t2_tau_error_exceeds_30_percent():
    recs = records()
    recs["T2"]["e8c"] = e8c(0.31)
    result = toy_gate.evaluate_gate(recs)
    assert result["t2"]["tau"]["verdict"] == "physical reading withdrawn"
    assert "withdrawn" in result["t2"]["tau"]["reason"]
    assert result["gate"]["verdict"] == "fail" and result["gate"]["physical_reading_withdrawn"] is True


# --- undefined statistics are inconclusive ----------------------------------------------------------------------------

def test_none_from_gw_test_is_inconclusive_never_confirmed():
    recs = records()
    recs["T0b"]["e7"] = e7(series=[0.0] * N)
    assert gw_test([0.0] * N)["p_value"] is None
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H5"]["verdict"] == "inconclusive"
    assert result["gate"]["verdict"] == "inconclusive" and result["gate"]["parts"]["T0b"] == "inconclusive"


def test_none_from_equivalence_dm_is_inconclusive_never_equivalent():
    recs = records()
    recs["T1_no_residual"]["e7"] = e7(gain=0.1, series=[0.5] * N, h7b=contrast(0.0, adjusted=0.6, interval=(-1.0, 1.0)))
    assert equivalence_dm([0.5] * N, 1.0)["equivalent"] is None
    result = toy_gate.evaluate_gate(recs)
    assert result["controls"]["T1c_no_residual"]["H5"]["verdict"] == "inconclusive"
    assert result["gate"]["verdict"] == "inconclusive" and result["gate"]["parts"]["T1"] == "inconclusive"


IDENTICAL_REASON = "forecasts identical (corrector discarded): equivalence is exact"


def _t1c(series, margin=1.0):
    recs = records()
    recs["T1_no_residual"]["e7"] = e7(gain=0.0, series=series, h7b=contrast(0.0, adjusted=0.6, interval=(-1.0, 1.0)))
    if margin is not None:
        recs["T1_no_residual"]["e7"]["gate_series"]["H7a"]["margin"] = margin
    return recs


def test_identical_forecasts_zero_differential_refute_h5_in_t1c_and_the_evidence_says_why():
    assert equivalence_dm([0.0] * N, 1.0)["equivalent"] is None  # the helper itself is unchanged
    result = toy_gate.evaluate_gate(_t1c([0.0] * N))
    row = result["controls"]["T1c_no_residual"]["H5"]
    assert row["verdict"] == "refuted"
    assert row["evidence"]["equivalence"]["equivalent"] is True
    assert row["evidence"]["equivalence"]["reason"] == IDENTICAL_REASON
    assert row["evidence"]["equivalence"]["origins"] == N
    assert result["gate"]["verdict"] == "pass" and result["gate"]["parts"]["T1"] == "pass"
    json.dumps(result)


def test_identical_series_rule_applies_to_the_t1a_control_only_when_that_series_is_all_zero():
    recs = records()
    recs["T1_no_temperature"]["e3"] = e3(0.0, series={"differential": [0.0] * N, "margin": 1.0})
    row = toy_gate.evaluate_gate(recs)["controls"]["T1a_no_temperature"]["H1"]
    assert row["verdict"] == "refuted" and row["evidence"]["equivalence"]["reason"] == IDENTICAL_REASON
    recs["T1_no_temperature"]["e3"] = e3(0.0, series={"differential": [0.0] * (N - 1) + [1e-12], "margin": 1.0})
    row = toy_gate.evaluate_gate(recs)["controls"]["T1a_no_temperature"]["H1"]
    assert "reason" not in row["evidence"]["equivalence"] or row["evidence"]["equivalence"].get("reason") != IDENTICAL_REASON


@pytest.mark.parametrize("series", [[0.5] * N, [-0.5] * N, [0.0] * (N - 1) + [float("nan")], [float("nan")] * N, [], [0.5], [0.5, -0.5], None])
def test_other_undefined_equivalence_cases_stay_inconclusive_never_equivalent(series):
    result = toy_gate.evaluate_gate(_t1c(series))
    row = result["controls"]["T1c_no_residual"]["H5"]
    assert row["verdict"] == "inconclusive"
    assert row["evidence"]["equivalence"] is None or row["evidence"]["equivalence"].get("equivalent") is not True
    assert result["gate"]["verdict"] == "inconclusive" and result["gate"]["parts"]["T1"] == "inconclusive"


def test_missing_series_or_margin_record_stays_inconclusive():
    recs = records()
    del recs["T1_no_residual"]["e7"]["gate_series"]
    assert toy_gate.evaluate_gate(recs)["controls"]["T1c_no_residual"]["H5"]["verdict"] == "inconclusive"
    recs = _t1c([0.0] * N)
    del recs["T1_no_residual"]["e7"]["gate_series"]["H7a"]["margin"]
    assert toy_gate.evaluate_gate(recs)["controls"]["T1c_no_residual"]["H5"]["verdict"] == "inconclusive"


def test_a_normal_differential_still_goes_through_equivalence_dm():
    series = flat()["differential"]
    row = toy_gate.evaluate_gate(_t1c(series))["controls"]["T1c_no_residual"]["H5"]
    direct = equivalence_dm(series, 1.0, 1, alpha=0.05)
    assert row["verdict"] == "refuted"
    assert row["evidence"]["equivalence"]["p_value"] == direct["p_value"]
    assert row["evidence"]["equivalence"].get("reason") != IDENTICAL_REASON


def test_gate_fails_when_a_control_confirms_even_if_another_control_is_identical():
    recs = _t1c([0.0] * N)
    recs["T1_no_spectral"]["e6"] = e6(growth=0.1)  # the band error falls although no band exists
    result = toy_gate.evaluate_gate(recs)
    assert result["controls"]["T1c_no_residual"]["H5"]["verdict"] == "refuted"
    assert result["controls"]["T1b_no_spectral"]["H4a"]["verdict"] == "confirmed"
    assert result["gate"]["verdict"] == "fail" and result["gate"]["parts"]["T1"] == "fail"


def test_a_missing_record_or_number_is_inconclusive_and_a_failure_still_wins_over_it():
    recs = records()
    del recs["T2"]
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["verdict"] == "inconclusive" and result["t2"]["tau"]["verdict"] == "inconclusive"
    recs["T0a"]["e8c"]["groups"]["S"]["mean_error"] = None
    assert toy_gate.evaluate_gate(recs)["hypotheses"]["H3a"]["verdict"] == "inconclusive"
    recs["T0a"]["e3"] = e3(0.0)  # a definite failure beside the undecided parts
    assert toy_gate.evaluate_gate(recs)["gate"]["verdict"] == "fail"


def test_a_control_that_is_not_confirmed_but_not_equivalent_either_is_inconclusive():
    recs = records()
    recs["T1_no_temperature"]["e3"] = e3(0.1, series={"differential": negative(1.5), "margin": 1.0})  # beyond the margin, yet the gain rule is not met
    result = toy_gate.evaluate_gate(recs)
    assert result["controls"]["T1a_no_temperature"]["H1"]["verdict"] == "inconclusive"
    assert result["gate"]["verdict"] == "inconclusive"


def test_a_spectral_control_without_a_measurable_band_cannot_confirm_the_hypothesis():
    recs = records()
    recs["T1_no_spectral"]["e6"] = e6(zero=float("nan"), eta=float("nan"), growth=0.0, measurable=False, interval=(float("nan"), float("nan")))
    row = toy_gate.evaluate_gate(recs)["controls"]["T1b_no_spectral"]["H4a"]
    assert row["verdict"] == "refuted" and row["evidence"]["no_measurable_band"] is True
    recs["T1_no_spectral"]["e6"] = e6(zero=float("nan"), eta=float("nan"), growth=0.0, measurable=True, interval=(float("nan"), float("nan")))
    assert toy_gate.evaluate_gate(recs)["controls"]["T1b_no_spectral"]["H4a"]["verdict"] == "inconclusive"


# --- the thresholds at their exact edges ------------------------------------------------------------------------------

def test_tau_error_edge_is_inclusive_at_15_percent():
    assert toy_gate.judge_h3a(e8c(0.15), 0.15)["verdict"] == "confirmed"
    assert toy_gate.judge_h3a(e8c(0.1500001), 0.15)["verdict"] == "not confirmed"
    mixed = e8c(0.10)
    mixed["groups"]["L"]["mean_error"] = 0.16
    assert toy_gate.judge_h3a(mixed, 0.15)["verdict"] == "partially confirmed"


@pytest.mark.parametrize("key", ["H3a", "H3c"])
def test_structural_margin_edge_is_inclusive_at_one_point(key):
    th = toy_gate.THRESHOLDS
    rec = {"contrasts": {key: contrast(1.0)}}
    assert toy_gate.judge_structural(rec, key, th)["verdict"] == "confirmed"
    rec["contrasts"][key]["gain_pp"] = 0.999
    assert toy_gate.judge_structural(rec, key, th)["verdict"] == "not confirmed"
    rec["contrasts"][key] = contrast(2.0, adjusted=0.05)  # the Holm-adjusted p must be strictly below alpha
    assert toy_gate.judge_structural(rec, key, th)["verdict"] == "not confirmed"
    rec["contrasts"][key] = contrast(2.0, interval=(-3.0, 0.0))  # the interval must lie entirely below zero
    assert toy_gate.judge_structural(rec, key, th)["verdict"] == "not confirmed"


def test_band_fall_and_hourly_growth_edges_at_10_percent_and_one_point():
    th = toy_gate.THRESHOLDS
    assert toy_gate.judge_h4a(e6(zero=10.0, eta=9.0, growth=1.0), th)["verdict"] == "partially confirmed"  # exactly 10 % and exactly 1 pp
    assert toy_gate.judge_h4a(e6(zero=10.0, eta=9.01, growth=1.0), th)["verdict"] == "not confirmed"
    assert toy_gate.judge_h4a(e6(zero=10.0, eta=9.0, growth=1.01), th)["verdict"] == "not confirmed"
    assert toy_gate.judge_h4a(e6(zero=10.0, eta=9.0, growth=0.5, holds=False), th)["verdict"] == "not confirmed"
    assert toy_gate.judge_h4a(e6(zero=float("nan"), eta=float("nan")), th)["verdict"] == "inconclusive"


def test_correction_edge_is_inclusive_at_one_point():
    th = toy_gate.THRESHOLDS
    assert toy_gate.judge_h5(e7(gain=1.0), th)["verdict"] == "confirmed"
    assert toy_gate.judge_h5(e7(gain=0.999), th)["verdict"] == "not confirmed"
    assert toy_gate.judge_h5(e7(gain=2.0, h7b=contrast(0.0, adjusted=0.5, interval=(-1.0, 1.0))), th)["verdict"] == "not confirmed"  # must also beat the network without physics


def test_t2_limit_is_inclusive_at_30_percent():
    th = toy_gate.THRESHOLDS
    assert toy_gate.judge_t2_tau(e8c(0.30), th)["verdict"] == "within limit"
    assert toy_gate.judge_t2_tau(e8c(0.3000001), th)["verdict"] == "physical reading withdrawn"


def test_pp_margin_is_the_series_margin_of_one_point_of_nrmse():
    rng = np.random.default_rng(0)
    meas = rng.uniform(1, 3, size=(N, 24))
    pred = meas + rng.normal(0, 0.3, size=meas.shape)
    sse, count, mean = float(((pred - meas) ** 2).sum()), meas.size, float(meas.mean())
    margin = toy_gate.pp_margin(sse, count, mean, N, 1.0)
    better = 100 * np.sqrt((sse - margin * N) / count) / mean
    assert 100 * np.sqrt(sse / count) / mean - better == pytest.approx(1.0, abs=1e-9)  # exactly one point lower
    assert toy_gate.pp_margin(sse, count, mean, N, 2.0) > margin


def test_collect_series_gives_the_differential_and_its_margin():
    rng = np.random.default_rng(1)
    origins = [0, 24, 48]
    campaign = SimpleNamespace(groups={g: rng.uniform(1, 3, size=24 * 5) for g in GROUPS})
    meas = {g: np.stack([campaign.groups[g][o : o + 24] for o in origins]) for g in GROUPS}
    left = {g: (meas[g] + 0.1)[None] for g in GROUPS}
    right = {g: (meas[g] + 0.3)[None] for g in GROUPS}
    out = toy_gate.collect_series("e7", {"origins": origins, "draws_by_arm": {"hybrid": left, "physics": right}}, campaign)
    d = np.array(out["H7a"]["differential"])
    assert d.shape == (3,) and np.allclose(d, 4 * 24 * (0.1**2 - 0.3**2)) and out["H7a"]["margin"] > 0
    assert toy_gate.collect_series("e3", {"origins": origins, "draws_by_arm": {"full": left, "free_head": {g: right[g][0] for g in GROUPS}}}, campaign)["H3a"]["differential"] == out["H7a"]["differential"]
    assert toy_gate.collect_series("e6", {"origins": origins}, campaign) == {}


def test_run_gate_reads_the_records_and_writes_gate_json(tmp_path):
    base = tmp_path / "toy-gate"
    for world, per in records().items():
        for name, record in per.items():
            (base / world).mkdir(parents=True, exist_ok=True)
            (base / world / f"{name}.json").write_text(json.dumps(record))
    result = toy_gate.run_gate(base)
    assert json.loads((base / "gate.json").read_text())["gate"]["verdict"] == result["gate"]["verdict"] == "pass"
    (base / "T2" / "e8c.json").write_text(json.dumps(e8c(0.4)))
    assert toy_gate.run_gate(base)["gate"]["verdict"] == "fail"


# --- the E3 / E6 parameters: defaults keep the previous behaviour ------------------------------------------------------

def test_e3_verdict_defaults_reproduce_the_previous_verdicts_on_a_fixed_fixture():
    assert inspect.signature(experiment_e3.verdict).parameters["margin_pp"].default is None
    assert inspect.signature(experiment_e3.run_e3).parameters["margin_pp"].default is None
    win = {"p_value": 0.01, "interval": [-2.0, -0.5], "adjusted_p": 0.02}
    weak = {"p_value": 0.2, "interval": [-2.0, 0.5]}
    assert experiment_e3.verdict(win, {"S": win, "A": weak}) == "supported"
    assert experiment_e3.verdict({**win, "gain_pp": 0.2}, {"S": win}) == "supported"  # a gain below any margin does not matter by default
    assert experiment_e3.verdict(weak, {"S": win, "A": weak}) == "partially supported"
    assert experiment_e3.verdict(weak, {"S": weak, "A": weak}) == "not supported"
    assert experiment_e3.verdict(win, {"S": win}, identifiable=False) == "inconclusive"
    # with the toy-gate margin the verdict needs the gain
    assert experiment_e3.verdict({**win, "gain_pp": 1.0}, {}, margin_pp=1.0) == "supported"
    assert experiment_e3.verdict({**win, "gain_pp": 0.99}, {}, margin_pp=1.0) == "not supported"
    assert experiment_e3.verdict(win, {}, margin_pp=1.0) == "not supported"  # no gain recorded: not met
    assert experiment_e3.verdict({**weak, "gain_pp": 0.2}, {"S": {**win, "gain_pp": 1.5}, "A": {**win, "gain_pp": 0.5}}, margin_pp=1.0) == "partially supported"


def test_e6_defaults_keep_the_two_point_margin_and_the_old_verdict():
    params = inspect.signature(experiment_e6.run_e6).parameters
    assert params["margin_pp"].default == experiment_e6.ADMISSIBLE_PP == 2.0 and params["min_band_fall"].default is None
    assert inspect.signature(experiment_e6.noninferiority_dm).parameters["margin_pp"].default == 2.0
    assert experiment_e6.verdict([-0.2, -0.01], True, True) == "partially supported"
    assert experiment_e6.verdict([-0.2, -0.01], True, True, fall_ok=True) == "partially supported"
    assert experiment_e6.verdict([-0.2, 0.01], True, True) == "not supported"
    assert experiment_e6.verdict([-0.2, -0.01], True, False) == "inconclusive"
    assert experiment_e6.verdict([-0.2, -0.01], True, True, fall_ok=False) == "not supported"


needs_data = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")


@needs_data
def test_e3_and_e6_smoke_with_and_without_the_toy_gate_parameters():
    from pi5rc.occupancy import load_calendar
    from pi5rc_Benchmark.toy_world import make_toy_campaign

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    calendar = load_calendar(CALENDAR)
    small = {"seeds": (42,), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20}, "bootstrap_repetitions": 20}
    plain = experiment_e3.run_e3(campaign, calendar, **small)
    assert all("gain_pp" not in r for r in plain["contrasts"].values())  # the record of every other run is unchanged
    gated = experiment_e3.run_e3(campaign, calendar, margin_pp=1.0, **small)
    for key, row in gated["contrasts"].items():
        assert row["margin_pp"] == 1.0 and np.isfinite(row["gain_pp"])
        assert {k: v for k, v in row.items() if k not in ("gain_pp", "margin_pp")} == plain["contrasts"][key]
    assert gated["contrasts"]["H3a"]["gain_pp"] == pytest.approx(gated["scores"]["free_head"] - gated["scores"]["full"])
    first = experiment_e6.run_e6(campaign, calendar, **small)
    assert first["H6b"]["margin_pp"] == 2.0 and "relative_fall" not in first["H6a"]
    second = experiment_e6.run_e6(campaign, calendar, margin_pp=1.0, min_band_fall=0.10, **small)
    assert second["H6b"]["margin_pp"] == 1.0 and second["H6a"]["min_band_fall"] == 0.10 and "relative_fall" in second["H6a"]
    assert second["H6b"]["margin_factor"] < first["H6b"]["margin_factor"]  # a 1 pp margin is stricter than 2 pp


# --- the poc wiring ---------------------------------------------------------------------------------------------------

@pytest.fixture()
def product(tmp_path, monkeypatch):
    (tmp_path / "poc-config.json").write_text((REAL_PRODUCT / "poc-config.json").read_text())
    monkeypatch.setattr(poc, "datasets_root", lambda _p: REAL_PRODUCT.parents[0] / "datasets")
    seen = {"calls": []}
    campaign = SimpleNamespace(groups={g: np.ones(24 * 3) for g in GROUPS}, timestamps=np.arange(72))
    monkeypatch.setattr(poc, "make_toy_campaign", lambda root, cal, seed=0, variant=None: (seen.__setitem__("variant", variant) or campaign, {}))
    monkeypatch.setattr(poc, "load_calendar", lambda path: "calendar")

    def stub(name):
        def run(*args, **kwargs):
            seen["calls"].append((name, kwargs))
            return {"stub": name, "draws_by_arm": {"x": 1}}
        return run

    for name in ("run_e0", "run_forecast_experiment", "run_e3", "run_e4", "run_e6", "run_e7", "run_e8c", "mismatch_gap"):
        monkeypatch.setattr(poc, name, stub(name))
    monkeypatch.setattr(poc, "mismatch_gap", lambda *a, **k: seen["calls"].append(("mismatch_gap", k)) or {"per_group_seed": {("S", 1): 0.5}, "per_group": {"S": 0.5}, "mean": 0.5})
    monkeypatch.setattr(poc.toy_gate, "collect_series", lambda name, record, campaign: {"series": name})
    return tmp_path, seen


def test_the_config_keeps_the_pilot_active_and_declares_4_seeds_by_5_repetitions_for_the_toy_gate():
    config = json.loads((REAL_PRODUCT / "poc-config.json").read_text())
    assert config["active"] == "pilot" and config["toy_gate"]["active"] == "pilot"
    assert poc.scale({"pilot": config["toy_gate"]["pilot"], "declared": config["toy_gate"]["declared"]}, pilot=False) == {
        "seeds": [42, 1337, 2026, 9999], "repetitions": 5, "bootstrap_repetitions": 2000}
    assert config["toy_gate"]["pilot"]["repetitions"] == 1 and config["toy_gate"]["pilot"]["seeds"] == [42]
    assert poc.scale(config, pilot=False) == {"seeds": [42, 1337, 2026, 9999], "repetitions": 5, "bootstrap_repetitions": 2000}  # the poc scale is untouched
    worlds = config["toy_gate"]["worlds"]
    assert worlds == {
        "T0a": ["e0", "e1", "e2", "e3", "e8c"], "T0b": ["e6", "e7"], "T1_no_temperature": ["e0", "e1", "e2", "e3"],
        "T1_no_spectral": ["e6"], "T1_no_residual": ["e7"], "T2": ["e1", "e2", "e7", "e8c", "mismatch_gap"],
        "T2_strong": ["e8c", "mismatch_gap", "e7"]}
    assert sorted(worlds["T2_strong"]) == sorted(set(worlds["T2"]) - {"e1", "e2"})
    assert config["toy_gate"]["thresholds"]["e3_aggregate_a_cap"] == 0.97
    assert not any("e4" in v for v in worlds.values())
    assert poc.EXPERIMENTS == ("e1", "e2", "e3", "e4", "e6", "e7")


def test_run_toy_world_selects_the_variant_and_runs_e0_e8c_and_the_mlp_arm_at_the_active_pilot_scale(product):
    path, seen = product
    poc.run_arms(path, variant="T2")
    assert seen["variant"] == "T2"
    base = path / "Results/toy-gate/T2"
    written = {p.stem for p in base.glob("*.json")}
    assert written == {"e1", "e2", "e7", "e8c", "mismatch_gap", "run-scale"}
    kinds = dict(seen["calls"])
    assert kinds["run_e8c"]["threshold"] == 0.30 and kinds["run_e8c"]["seeds"] == [42] and kinds["run_e8c"]["repetitions"] == 1
    assert "mlp_data_only_simple" in kinds["run_forecast_experiment"]["baselines"] and kinds["run_forecast_experiment"]["mlp_params"] == {}
    record = json.loads((base / "e7.json").read_text())
    assert record["variant"] == "T2" and record["gate_series"] == {"series": "e7"} and "draws_by_arm" not in record
    assert json.loads((base / "run-scale.json").read_text())["pilot"] is True
    assert not (path / "Results/poc").exists()  # the poc records are not touched


def test_run_toy_world_t0a_passes_the_v11_thresholds_and_the_t0_e8c_threshold(product):
    path, seen = product
    poc.run_toy_world(path, "T0a", experiments=("e3", "e6", "e8c", "e0"))
    kinds = dict(seen["calls"])
    assert kinds["run_e3"]["aggregate_a_cap"] == 0.97  # the toy gate worlds pass the cap; no other run does
    assert kinds["run_e3"]["margin_pp"] == 1.0 and kinds["run_e6"]["margin_pp"] == 1.0 and kinds["run_e6"]["min_band_fall"] == 0.10
    assert kinds["run_e8c"]["threshold"] == 0.15 and seen["variant"] == "T0a"
    assert (path / "Results/toy-gate/T0a/e0.json").exists()
    with pytest.raises(ValueError):
        poc.run_toy_world(path, "T0b", experiments=("e9",))


def test_run_toy_world_uses_the_declared_scale_only_when_asked(product):
    path, seen = product
    poc.run_toy_world(path, "T1_no_residual", pilot=False, experiments=("e8c",))
    kind = dict(seen["calls"])["run_e8c"]
    assert kind["seeds"] == [42, 1337, 2026, 9999] and kind["repetitions"] == 5


def test_gate_toy_writes_the_gate_record_under_results_toy_gate(product):
    path, _ = product
    for world, per in records().items():
        for name, record in per.items():
            (path / "Results/toy-gate" / world).mkdir(parents=True, exist_ok=True)
            (path / "Results/toy-gate" / world / f"{name}.json").write_text(json.dumps(record))
    assert poc.gate_toy(path)["gate"]["verdict"] == "pass"
    assert json.loads((path / "Results/toy-gate/gate.json").read_text())["gate"]["verdict"] == "pass"


def test_copy_of_records_is_not_mutated_by_the_gate():
    recs = records()
    snapshot = copy.deepcopy(recs)
    toy_gate.evaluate_gate(recs)
    assert recs == snapshot


# --- H3a and the T2 tau limit are judged in S and L only; A and C are a declared diagnostic (toy gate S12) -------------

def e8c_groups(**errors):
    """An E8.c record with a per-group mean error; groups not named keep 0.05."""
    rec = e8c(0.05)
    for g, v in errors.items():
        rec["groups"][g]["mean_error"] = v
        rec["groups"][g]["interval"] = [v * 0.5, v * 1.5] if v is not None else None
    return rec


def test_h3a_passes_when_s_and_l_are_within_15_percent_even_if_a_and_c_are_far_off():
    row = toy_gate.judge_h3a(e8c_groups(S=0.05, L=0.10, A=0.40, C=1.00), 0.15)
    assert row["verdict"] == "confirmed"
    recs = records()
    recs["T0a"]["e8c"] = e8c_groups(S=0.05, L=0.10, A=0.40, C=1.00)
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H3a"]["verdict"] == "confirmed" and result["gate"]["verdict"] == "pass"


def test_h3a_fails_when_l_is_outside_15_percent_whatever_a_and_c_do():
    row = toy_gate.judge_h3a(e8c_groups(S=0.05, L=0.20, A=0.01, C=0.01), 0.15)
    assert row["verdict"] == "partially confirmed"  # S within, L not
    row = toy_gate.judge_h3a(e8c_groups(S=0.30, L=0.20, A=0.01, C=0.01), 0.15)
    assert row["verdict"] == "not confirmed"
    recs = records()
    recs["T0a"]["e8c"] = e8c_groups(S=0.05, L=0.20, A=0.01, C=0.01)
    assert toy_gate.evaluate_gate(recs)["gate"]["verdict"] == "fail"


def test_partial_means_exactly_one_of_s_and_l_is_within_and_a_c_cannot_make_it_partial():
    assert toy_gate.judge_h3a(e8c_groups(S=0.30, L=0.10, A=0.01, C=0.01), 0.15)["verdict"] == "partially confirmed"
    assert toy_gate.judge_h3a(e8c_groups(S=0.30, L=0.30, A=0.01, C=0.01), 0.15)["verdict"] == "not confirmed"


def test_a_and_c_are_reported_as_a_diagnostic_with_error_interval_and_no_verdict():
    row = toy_gate.judge_h3a(e8c_groups(S=0.05, L=0.10, A=0.40, C=1.00), 0.15)
    diag = row["diagnostic"]
    assert set(diag["groups"]) == {"A", "C"}
    assert diag["groups"]["A"]["mean_error"] == 0.40 and diag["groups"]["A"]["interval"] == pytest.approx([0.2, 0.6])
    assert set(diag["groups"]["A"]) == {"mean_error", "interval"}
    assert diag["groups"]["C"]["mean_error"] == 1.00 and diag["groups"]["C"]["interval"] == pytest.approx([0.5, 1.5])
    assert "threshold" not in diag and "verdict" not in diag
    assert all("verdict" not in v and "threshold" not in v and "within" not in v for v in diag["groups"].values())
    assert "A10" in diag["reason"] and "r17" in diag["reason"] and "single-pole" in diag["reason"]
    assert set(row["interval"]) == {"S", "L"} and set(row["evidence"]["mean_error"]) == {"S", "L"}
    assert row["evidence"]["groups_read"] == ["S", "L"]


def test_a_and_c_missing_or_failed_do_not_change_the_verdict():
    rec = e8c_groups(S=0.05, L=0.10, A=None)
    rec["groups"]["C"]["fit_failed"] = True
    row = toy_gate.judge_h3a(rec, 0.15)
    assert row["verdict"] == "confirmed" and row["diagnostic"]["groups"]["A"]["mean_error"] is None
    del rec["groups"]["C"]
    assert toy_gate.judge_h3a(rec, 0.15)["verdict"] == "confirmed"


def test_none_or_failed_s_or_l_is_inconclusive():
    for g in ("S", "L"):
        rec = e8c_groups(S=0.05, L=0.10)
        rec["groups"][g]["mean_error"] = None
        assert toy_gate.judge_h3a(rec, 0.15)["verdict"] == "inconclusive"
        rec = e8c_groups(S=0.05, L=0.10)
        rec["groups"][g]["fit_failed"] = True
        assert toy_gate.judge_h3a(rec, 0.15)["verdict"] == "inconclusive"
    assert toy_gate.judge_h3a(None, 0.15)["verdict"] == "inconclusive"


def test_h3a_edges_at_exactly_15_percent_in_s_and_l_and_a_c_are_ignored():
    assert toy_gate.judge_h3a(e8c_groups(S=0.15, L=0.15, A=0.9, C=0.9), 0.15)["verdict"] == "confirmed"
    assert toy_gate.judge_h3a(e8c_groups(S=0.15, L=0.1500001, A=0.0, C=0.0), 0.15)["verdict"] == "partially confirmed"


def test_t2_tau_uses_s_and_l_only_with_the_30_percent_edge_and_withdraws_on_s_or_l():
    th = toy_gate.THRESHOLDS
    assert toy_gate.judge_t2_tau(e8c_groups(S=0.30, L=0.30, A=0.9, C=2.0), th)["verdict"] == "within limit"
    for bad in ({"S": 0.3000001}, {"L": 0.3000001}):
        row = toy_gate.judge_t2_tau(e8c_groups(**{"S": 0.1, "L": 0.1, "A": 0.1, "C": 0.1, **bad}), th)
        assert row["verdict"] == "physical reading withdrawn" and "withdrawn" in row["reason"]
    row = toy_gate.judge_t2_tau(e8c_groups(S=0.1, L=0.1, A=0.9, C=2.0), th)
    assert set(row["diagnostic"]["groups"]) == {"A", "C"} and "verdict" not in row["diagnostic"]
    assert toy_gate.judge_t2_tau(e8c_groups(S=0.1, L=None), th)["verdict"] == "inconclusive"


def test_physical_reading_withdrawn_is_decided_by_s_and_l_in_the_gate_record():
    recs = records()
    recs["T2"]["e8c"] = e8c_groups(S=0.1, L=0.1, A=0.9, C=0.9)
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["physical_reading_withdrawn"] is False and result["gate"]["verdict"] == "pass"
    recs["T2"]["e8c"] = e8c_groups(S=0.1, L=0.4, A=0.0, C=0.0)
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["physical_reading_withdrawn"] is True and result["gate"]["verdict"] == "fail"


def test_the_gate_record_names_the_groups_it_read_and_carries_the_diagnostic():
    recs = records()
    recs["T0a"]["e8c"] = e8c_groups(S=0.05, L=0.10, A=0.40, C=1.00)
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["tau_groups"] == ["S", "L"]
    assert result["gate"]["tau_diagnostic_groups"] == ["A", "C"]
    assert result["hypotheses"]["H3a"]["evidence"]["groups_read"] == ["S", "L"]
    assert result["t2"]["tau"]["evidence"]["groups_read"] == ["S", "L"]
    assert result["diagnostic"]["T0a"]["groups"]["A"]["mean_error"] == 0.40
    assert result["diagnostic"]["T2"]["groups"]["C"]["mean_error"] == 0.25
    assert "threshold" not in result["diagnostic"]["T0a"] and "verdict" not in result["diagnostic"]["T0a"]
    assert "S and L" in result["gate"]["rule"]


# --- T2 moderate is the gate's T2; T2_strong is a diagnostic block without verdict (toy gate S15) -----------------------

def strong_records(tau=0.9, gain=0.0, gap=2.0):
    return {"e8c": e8c_groups(S=tau, L=tau * 0.5, A=1.5, C=2.5), "e7": e7(gain=gain), "mismatch_gap": {"mean": gap, "per_group": {g: gap for g in GROUPS}}}


def test_the_gate_ignores_t2_strong_for_its_verdict_even_when_it_is_terrible():
    base = toy_gate.evaluate_gate(records())
    recs = records()
    recs["T2_strong"] = strong_records(tau=5.0, gain=-3.0, gap=4.0)  # tau error 500 %, the hybrid worsens the physics
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["verdict"] == "pass" == base["gate"]["verdict"]
    assert result["gate"]["parts"] == base["gate"]["parts"] and result["gate"]["reasons"] == base["gate"]["reasons"]
    assert result["gate"]["physical_reading_withdrawn"] is False
    assert result["t2"] == base["t2"] and result["hypotheses"] == base["hypotheses"] and result["controls"] == base["controls"]
    assert "T2_strong" not in result["gate"]["parts"]


def test_the_t2_rule_reads_the_moderate_t2_not_t2_strong():
    recs = records()
    recs["T2_strong"] = strong_records(tau=0.05, gain=1.0, gap=1.0)  # strong looks perfect ...
    recs["T2"]["e8c"] = e8c(0.4)  # ... moderate breaks the limit
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["verdict"] == "fail" and result["gate"]["physical_reading_withdrawn"] is True


def test_t2_strong_is_listed_as_a_diagnostic_with_s_and_l_tau_errors_and_its_recovery_and_no_verdict():
    recs = records()
    recs["T2_strong"] = strong_records(tau=0.6, gain=0.5, gap=2.0)
    result = toy_gate.evaluate_gate(recs)
    block = result["t2_strong"]
    assert block["world"] == "T2_strong"
    assert block["tau_error"] == {"S": 0.6, "L": 0.3} and block["groups_read"] == ["S", "L"]
    assert block["recovery"]["removed_fraction"] == pytest.approx(0.25) and block["recovery"]["gap_pp"] == 2.0 and block["recovery"]["hybrid_gain_pp"] == 0.5
    assert block["diagnostic"]["groups"]["A"]["mean_error"] == 1.5 and block["diagnostic"]["groups"]["C"]["mean_error"] == 2.5
    assert "verdict" not in block and "verdict" not in block["recovery"] and "no verdict" in block["reason"]
    assert result["diagnostic"]["T2_strong"] == block
    import json as _json
    _json.dumps(result, default=str)


def test_t2_strong_diagnostic_is_empty_but_present_when_its_records_are_missing_and_never_inconclusive():
    result = toy_gate.evaluate_gate(records())
    block = result["t2_strong"]
    assert block["tau_error"] == {"S": None, "L": None} and block["recovery"]["removed_fraction"] is None
    assert result["gate"]["verdict"] == "pass"


def test_t2_strong_records_are_read_from_disk_and_do_not_change_the_gate(tmp_path):
    base = tmp_path / "toy-gate"
    recs = records()
    recs["T2_strong"] = strong_records(tau=0.8)
    for world, per in recs.items():
        for name, record in per.items():
            (base / world).mkdir(parents=True, exist_ok=True)
            (base / world / f"{name}.json").write_text(json.dumps(record))
    result = toy_gate.run_gate(base)
    assert result["gate"]["verdict"] == "pass" and result["t2_strong"]["tau_error"]["S"] == 0.8
    assert json.loads((base / "gate.json").read_text())["t2_strong"]["tau_error"]["L"] == pytest.approx(0.4)


def test_run_toy_world_t2_strong_uses_the_t2_limit_for_its_e8c_read_and_no_cap_for_e3(product):
    path, seen = product
    poc.run_toy_world(path, "T2_strong")
    assert seen["variant"] == "T2_strong"
    assert {p.stem for p in (path / "Results/toy-gate/T2_strong").glob("*.json")} == {"e7", "e8c", "mismatch_gap", "run-scale"}
    assert dict(seen["calls"])["run_e8c"]["threshold"] == 0.30


# --- S16 (a): H4a at T0b is partial support when at least one group meets the criterion ---------------------------------

def h4a(**kw):
    return toy_gate.judge_h4a(e6(**kw), toy_gate.THRESHOLDS)


def test_h4a_is_partially_confirmed_when_one_group_meets_both_criteria_and_the_others_do_not():
    row = h4a(zero=10.0, eta=10.0, growth=0.2, per_group={"S": (10.0, 8.0)})  # S falls 20 %, A, C and L do not move
    assert row["verdict"] == "partially confirmed"
    assert row["evidence"]["groups_met"] == ["S"]
    assert row["evidence"]["per_group"]["S"]["relative_fall"] == pytest.approx(0.2)
    assert row["evidence"]["per_group"]["L"]["relative_fall"] == pytest.approx(0.0) and row["evidence"]["per_group"]["L"]["met"] is False
    assert row["evidence"]["hourly_growth_pp"] == 0.2 and row["interval"] == [-0.6, -0.4]


def test_h4a_is_not_confirmed_when_no_group_meets_the_criterion():
    assert h4a(zero=10.0, eta=9.5, growth=0.2)["verdict"] == "not confirmed"  # every group falls 5 %
    row = h4a(zero=10.0, eta=10.0, growth=0.2)
    assert row["verdict"] == "not confirmed" and row["evidence"]["groups_met"] == []
    assert h4a(zero=10.0, eta=5.0, growth=1.5, holds=False)["verdict"] == "not confirmed"  # a big fall with the hourly NRMSE growing too much


def test_h4a_is_never_confirmed_even_when_every_group_meets_the_criterion():
    row = h4a(zero=10.0, eta=5.0, growth=0.0)
    assert row["verdict"] == "partially confirmed" and row["evidence"]["groups_met"] == list(GROUPS)
    assert toy_gate.CONFIRMED != row["verdict"]


def test_h4a_is_inconclusive_when_no_band_is_measurable_or_the_numbers_are_missing_or_nan():
    nan = float("nan")
    assert h4a(zero=nan, eta=nan, per_group={g: None for g in GROUPS})["verdict"] == "inconclusive"
    assert h4a(zero=10.0, eta=5.0, measurable=False)["verdict"] == "inconclusive"
    assert h4a(zero=10.0, eta=5.0, growth=None)["verdict"] == "inconclusive"
    assert h4a(zero=10.0, eta=5.0, holds=None)["verdict"] == "inconclusive"
    assert toy_gate.judge_h4a(None, toy_gate.THRESHOLDS)["verdict"] == "inconclusive"
    assert toy_gate.judge_h4a({}, toy_gate.THRESHOLDS)["verdict"] == "inconclusive"
    assert h4a(zero=10.0, eta=nan)["verdict"] == "inconclusive"


def test_h4a_ignores_groups_without_a_measurable_band_and_judges_the_rest():
    row = h4a(zero=10.0, eta=10.0, per_group={"S": None, "A": None, "C": (10.0, 8.5)})
    assert row["verdict"] == "partially confirmed" and row["evidence"]["groups_met"] == ["C"]
    assert row["evidence"]["per_group"]["S"]["measurable"] is False and row["evidence"]["measurable_groups"] == ["C", "L"]
    only = h4a(zero=10.0, eta=10.0, per_group={"S": None, "A": None, "C": None})
    assert only["verdict"] == "not confirmed"  # L is measurable and does not fall


def test_h4a_edges_exactly_at_10_percent_fall_and_one_point_of_growth_per_group():
    assert h4a(zero=10.0, eta=10.0, growth=1.0, per_group={"S": (10.0, 9.0)})["verdict"] == "partially confirmed"  # exactly 10 % and exactly 1 pp
    assert h4a(zero=10.0, eta=10.0, growth=1.0, per_group={"S": (10.0, 9.01)})["verdict"] == "not confirmed"  # 9.9 %
    assert h4a(zero=10.0, eta=10.0, growth=1.0001, per_group={"S": (10.0, 9.0)})["verdict"] == "not confirmed"  # growth above 1 pp
    assert h4a(zero=10.0, eta=10.0, growth=0.5, holds=False, per_group={"S": (10.0, 9.0)})["verdict"] == "not confirmed"  # H6b does not hold


def test_h4a_falls_back_to_the_band_detail_summaries_when_there_are_no_per_group_means():
    rec = e6(zero=10.0, eta=10.0)
    for arm in ("eta", "eta_zero"):
        del rec["arms"][arm]["band_error_by_group"]
        for g in GROUPS:
            rec["band_detail"][arm][g]["summary"] = 10.0
    rec["band_detail"]["eta"]["L"]["summary"] = 7.0
    row = toy_gate.judge_h4a(rec, toy_gate.THRESHOLDS)
    assert row["verdict"] == "partially confirmed" and row["evidence"]["groups_met"] == ["L"]


def test_gate_t0b_passes_with_h4a_partial_and_h5_confirmed_and_fails_with_h4a_not_confirmed_or_h5_failing():
    recs = records()
    recs["T0b"]["e6"] = e6(zero=10.0, eta=10.0, per_group={"S": (10.0, 8.0)})
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H4a"]["verdict"] == "partially confirmed" and result["hypotheses"]["H5"]["verdict"] == "confirmed"
    assert result["gate"]["parts"]["T0b"] == "pass" and result["gate"]["verdict"] == "pass" and result["gate"]["reasons"] == []
    failing_h4a = records()
    failing_h4a["T0b"]["e6"] = e6(zero=10.0, eta=10.0)
    result = toy_gate.evaluate_gate(failing_h4a)
    assert result["gate"]["parts"]["T0b"] == "fail" and result["gate"]["verdict"] == "fail"
    assert any(r.startswith("T0b H4a: not confirmed") for r in result["gate"]["reasons"])
    failing_h5 = copy.deepcopy(recs)
    failing_h5["T0b"]["e7"] = e7(gain=0.4)
    result = toy_gate.evaluate_gate(failing_h5)
    assert result["hypotheses"]["H4a"]["verdict"] == "partially confirmed"
    assert result["gate"]["parts"]["T0b"] == "fail" and result["gate"]["verdict"] == "fail"


def test_gate_t0b_with_h4a_inconclusive_stays_inconclusive_and_h4a_partial_gives_no_reason():
    recs = records()
    recs["T0b"]["e6"] = e6(zero=float("nan"), eta=float("nan"), per_group={g: None for g in GROUPS})
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["parts"]["T0b"] == "inconclusive" and result["gate"]["verdict"] == "inconclusive"
    ok = toy_gate.evaluate_gate(records())
    assert not any("H4a" in r for r in ok["gate"]["reasons"])


def test_h3a_partial_still_does_not_pass_the_gate():
    recs = records()
    recs["T0a"]["e8c"] = e8c_groups(S=0.05, L=0.5)
    result = toy_gate.evaluate_gate(recs)
    assert result["hypotheses"]["H3a"]["verdict"] == "partially confirmed" and result["gate"]["parts"]["T0a"] == "fail"


def test_h4a_control_t1b_still_refutes_not_confirmed_with_equivalence_or_no_measurable_band_and_partial_is_a_defect():
    th = toy_gate.THRESHOLDS
    assert toy_gate.control_h4a(e6(zero=1.0, eta=1.0, growth=0.0, interval=(-0.02, 0.03)), th)["verdict"] == "refuted"
    assert toy_gate.control_h4a(e6(zero=1.0, eta=1.0, interval=(-0.5, 0.5)), th)["verdict"] == "inconclusive"  # not confirmed, equivalence not established
    nan = float("nan")
    assert toy_gate.control_h4a(e6(zero=nan, eta=nan, measurable=False, interval=(nan, nan)), th)["verdict"] == "refuted"
    row = toy_gate.control_h4a(e6(zero=10.0, eta=10.0, per_group={"S": (10.0, 8.0)}), th)  # one group falls in its own control: defective
    assert row["verdict"] == "confirmed" and "defective" in row["reason"]


# --- S16 (b): the T2 recovery is a diagnostic without threshold, verdict or effect on the gate -------------------------

def test_t2_gate_part_ignores_the_recovery_removed_fraction_zero_passes_with_tau_within_the_limit():
    recs = records()
    recs["T2"]["e7"] = e7(gain=0.0)  # the corrector is discarded: 0 % of the gap removed
    recs["T2"]["mismatch_gap"] = {"mean": 2.0, "per_group": {g: 2.0 for g in GROUPS}}
    result = toy_gate.evaluate_gate(recs)
    assert result["diagnostic"]["T2"]["recovery"]["removed_fraction"] == 0.0
    assert result["gate"]["parts"]["T2"] == "pass" and result["gate"]["verdict"] == "pass" and result["gate"]["reasons"] == []
    assert not any("recover" in r for r in result["gate"]["reasons"])


def test_t2_gate_part_does_not_depend_on_missing_or_negative_recovery_numbers_either():
    base = toy_gate.evaluate_gate(records())
    for gap, e7_record in (({"mean": None}, e7(gain=1.0)), ({"mean": 1.0}, {}), (None, None), ({"mean": 1.0}, e7(gain=-5.0)), ({"mean": 0.0}, e7(gain=1.0))):
        recs = records()
        recs["T2"]["mismatch_gap"], recs["T2"]["e7"] = gap, e7_record
        if e7_record is None:
            del recs["T2"]["e7"]
        result = toy_gate.evaluate_gate(recs)
        assert result["gate"]["parts"]["T2"] == "pass" and result["gate"]["verdict"] == "pass" == base["gate"]["verdict"]
        assert result["t2"] == base["t2"]


def test_t2_gate_part_still_fails_on_the_tau_limit_in_s_and_l():
    recs = records()
    recs["T2"]["e8c"] = e8c_groups(S=0.31)
    result = toy_gate.evaluate_gate(recs)
    assert result["gate"]["parts"]["T2"] == "fail" and result["gate"]["physical_reading_withdrawn"] is True
    assert any(r.startswith("T2 tau: physical reading withdrawn") for r in result["gate"]["reasons"])
    recs["T2"]["e8c"] = e8c_groups(S=None)
    assert toy_gate.evaluate_gate(recs)["gate"]["parts"]["T2"] == "inconclusive"


def test_the_t2_diagnostic_block_lists_the_recovery_without_a_verdict_or_threshold():
    recs = records()
    recs["T2"]["e7"] = e7(gain=0.4)
    recs["T2"]["mismatch_gap"] = {"mean": 1.0, "per_group": {g: 1.0 for g in GROUPS}}
    result = toy_gate.evaluate_gate(recs)
    block = result["diagnostic"]["T2"]["recovery"]
    assert block["removed_fraction"] == pytest.approx(0.4) and block["gap_pp"] == 1.0 and block["hybrid_gain_pp"] == 0.4
    assert block["per_group_gap_pp"] == {g: 1.0 for g in GROUPS} and block["world"] == "T2"
    assert "verdict" not in block and "threshold" not in json.dumps(block).lower() and "min_fraction" not in json.dumps(block)
    assert "not recovered" not in json.dumps(result) and "recovered" not in {r["verdict"] for r in result["t2"].values()}
    assert "recovery_fraction" not in toy_gate.THRESHOLDS and "recovery_fraction" not in result["inputs"]["thresholds"]
    assert "diagnostic" in block["reason"] and "no verdict" in block["reason"]
    assert result["diagnostic"]["T2"]["groups"]["A"]["mean_error"] == 0.25  # the A and C tau diagnostic stays beside it
    json.dumps(result, default=str)


def test_the_t2_recovery_diagnostic_handles_a_non_positive_gap_and_missing_numbers_with_none_and_no_verdict():
    for gap, rec in (({"mean": 0.0}, e7(gain=1.0)), ({"mean": -1.0}, e7(gain=1.0)), ({"mean": None}, e7(gain=1.0)), ({"mean": 1.0}, {"gain_pp": None}), (None, None)):
        block = toy_gate.t2_recovery_diagnostic(gap, rec)
        assert block["removed_fraction"] is None and "verdict" not in block
    block = toy_gate.t2_recovery_diagnostic({"mean": 2.0}, {"gain_pp": 0.99})
    assert block["removed_fraction"] == 0.495


def test_the_gate_text_says_h4a_partial_passes_and_the_t2_recovery_is_a_diagnostic():
    rule = toy_gate.evaluate_gate(records())["gate"]["rule"]
    assert "partial" in rule and "H4a" in rule and "diagnostic" in rule and "recover" in rule
    assert "diagnostic" in toy_gate.__doc__ and "partial" in toy_gate.__doc__


# --- the comparison runs (toy comparison table): a new entry and an opt-in flag, nothing else moves ------------------------

def test_the_config_declares_a_comparison_list_per_world_and_leaves_every_other_entry_as_it_was():
    toy = json.loads((REAL_PRODUCT / "poc-config.json").read_text())["toy_gate"]
    assert toy["comparison"] == {"T0a": ["e7c"], "T0b": ["e1", "e2", "e7c"]}
    assert toy["thresholds"] == {"e3_margin_pp": 1.0, "e6_margin_pp": 1.0, "e6_min_band_fall": 0.1, "e3_aggregate_a_cap": 0.97}
    assert toy["worlds"]["T0b"] == ["e6", "e7"] and toy["active"] == "pilot" and toy["mlp_params"] == {}
    assert "e7c" not in {name for names in toy["worlds"].values() for name in names}  # the declared lists never run the new arms
    assert "e7c" not in {name for names in toy_gate.WORLD_RECORDS.values() for name in names}  # and the gate never reads their record


def test_run_toy_world_with_the_comparison_flag_runs_the_comparison_list_with_the_truth_and_the_cap_and_keeps_the_declared_stamp(product, monkeypatch):
    path, seen = product
    monkeypatch.setattr(poc, "make_toy_campaign", lambda root, cal, seed=0, variant=None: (SimpleNamespace(groups={g: np.ones(72) for g in GROUPS}, timestamps=np.arange(72)), {"parameters": {"S": [1.0]}}))
    (path / "Results/toy-gate/T0b").mkdir(parents=True)
    (path / "Results/toy-gate/T0b/run-scale.json").write_text('{"declared": "stamp"}')
    poc.run_toy_world(path, "T0b", comparison=True)
    names = [name for name, _ in seen["calls"]]
    assert names == ["run_forecast_experiment", "run_forecast_experiment", "run_e7"]
    e7 = dict(seen["calls"])["run_e7"]
    assert e7["comparison"] == {"truth": {"S": [1.0]}, "aggregate_a_cap": 0.97} and e7["baselines"] == ()
    base = path / "Results/toy-gate/T0b"
    assert {p.stem for p in base.glob("*.json")} == {"e1", "e2", "e7c", "run-scale", "run-scale-comparison"}
    assert json.loads((base / "run-scale.json").read_text()) == {"declared": "stamp"}  # the declared run's stamp is not overwritten
    assert json.loads((base / "run-scale-comparison.json").read_text())["experiments"].keys() == {"e1", "e2", "e7c"}


def test_without_the_comparison_flag_the_declared_lists_run_unchanged_and_e7_gets_no_comparison_argument(product):
    path, seen = product
    poc.run_toy_world(path, "T0b")
    assert [name for name, _ in seen["calls"]] == ["run_e6", "run_e7"]
    assert "comparison" not in dict(seen["calls"])["run_e7"] and "baselines" not in dict(seen["calls"])["run_e7"]
    assert {p.stem for p in (path / "Results/toy-gate/T0b").glob("*.json")} == {"e6", "e7", "run-scale"}
    assert inspect.signature(poc.run_toy_world).parameters["comparison"].default is False
    assert inspect.signature(poc.run_arms).parameters["comparison"].default is False
