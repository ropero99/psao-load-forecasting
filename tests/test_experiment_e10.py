"""E10 of protocol v18: the assimilated forecast against the black boxes (pi5rc_Benchmark.experiment_e10).

Fast: tiny synthetic toy worlds, one draw, black boxes replaced by deterministic stand-ins; the declared 20-draw
campaign never runs here."""

from __future__ import annotations

import json
import math
import types

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc_Benchmark import experiment_e10 as e10


# noninferiority_margin_is_one_nrmse_point
def test_margin_is_the_summed_squared_error_gap_of_one_nrmse_point_per_origin():
    assert e10.noninferiority_margin(n_groups=2, mean_measured=2.0, nrmse_box=10.0) == pytest.approx(24 * 2 * 4 * (121 - 100) / 1e4)
    m, n = 3.0, 20.0
    mse_box, mse_edge = (n * m / 100) ** 2, ((n + 1) * m / 100) ** 2
    assert e10.noninferiority_margin(1, m, n) == pytest.approx(24 * (mse_edge - mse_box))


# strongest_box_chosen_on_validation
def test_strongest_box_is_the_lowest_pooled_validation_nrmse_whatever_the_test_block_says():
    meas = {"u1": np.full((20, 24), 2.0), "u2": np.full((20, 24), 4.0)}
    val = {"a": {u: np.repeat((meas[u] + 0.1)[None], 2, axis=0) for u in meas},
           "b": {u: np.repeat((meas[u] + 0.3)[None], 2, axis=0) for u in meas}}
    choice = e10.strongest_box(val, meas, ("u1", "u2"))
    assert choice["box"] == "a"
    assert choice["validation_pooled_nrmse"]["a"] < choice["validation_pooled_nrmse"]["b"]
    assert e10.strongest_box({"a": None, "b": val["b"]}, meas, ("u1", "u2"))["box"] == "b"


def _family_data(left_offset, box_offset, origins=30, seed=0):
    rng = np.random.default_rng(seed)
    meas = {u: 3.0 + rng.normal(0, 0.5, (origins, 24)) for u in ("w1", "w2", "w3")}
    left = {u: meas[u] + left_offset + rng.normal(0, 0.05, meas[u].shape) for u in meas}
    box = {u: np.repeat((meas[u] + box_offset + rng.normal(0, 0.05, meas[u].shape))[None], 2, axis=0) for u in meas}
    return left, box, meas


# holm_over_families_and_modes
def test_noninferiority_rows_use_the_margin_of_the_box_test_nrmse_and_holm_over_families_and_modes():
    families = {"pooled": ("w1", "w2", "w3"), "always_conditioned": ("w1", "w2"), "scheduled": ("w3",)}
    close = _family_data(0.05, 0.0)
    far = _family_data(1.5, 0.0, seed=1)
    rows = e10.noninferiority_rows({"one_step": close[0], "day_ahead": far[0]},
                                   {"one_step": close[1], "day_ahead": far[1]},
                                   {"one_step": close[2], "day_ahead": far[2]}, families, box="b")
    confirmatory = [r for r in rows if r["confirmatory"]]
    assert {(r["mode"], r["family"]) for r in confirmatory} == {(m, f) for m in e10.MODES for f in e10.FAMILIES_A}
    raw = [r["p_noninferiority"] for r in confirmatory]
    assert [r["holm_p"] for r in confirmatory] == pytest.approx(e10.holm(raw))
    by = {(r["mode"], r["family"]): r for r in rows}
    assert by[("one_step", "pooled")]["noninferior"] is True
    assert by[("day_ahead", "pooled")]["noninferior"] is False
    assert by[("one_step", "scheduled")]["confirmatory"] is False and by[("one_step", "scheduled")]["noninferior"] is None
    members = families["pooled"]
    m = float(np.mean(np.concatenate([close[2][u].ravel() for u in members])))
    box_nrmse = float(np.mean([e10.pooled_nrmse({u: close[1][u][i] for u in members}, {u: close[2][u] for u in members})
                               for i in range(2)]))
    assert by[("one_step", "pooled")]["margin"] == pytest.approx(e10.noninferiority_margin(3, m, box_nrmse))
    assert by[("one_step", "pooled")]["box_test_nrmse"] == pytest.approx(box_nrmse)


# win_rule_matches_e1_e2
def test_win_rule_matches_the_declared_e1_e2_reading():
    meas = {g: np.full((25, 24), 2.0) + np.arange(25)[:, None] * 0.1 for g in ("S", "L", "A", "C")}
    families = {"pooled": tuple(meas), "always_conditioned": ("S", "L"), "scheduled": ("A", "C")}
    better = {g: meas[g] + 0.1 + 0.01 * np.sin(np.arange(25))[:, None] for g in meas}
    worse = {g: meas[g] + 1.0 for g in meas}
    rows = e10.win_rows({"one_step": better, "day_ahead": worse}, {"one_step": worse, "day_ahead": better},
                        {"one_step": meas, "day_ahead": meas}, families)
    by = {(r["mode"], r["family"]): r for r in rows}
    assert by[("one_step", "pooled")]["win"] is True and by[("one_step", "pooled")]["statistic"] < 0
    assert by[("one_step", "pooled")]["interval"][1] < 0
    assert by[("day_ahead", "pooled")]["win"] is False
    assert [r["holm_p"] for r in rows if r["confirmatory"]] == pytest.approx(
        e10.holm([r["p_value"] for r in rows if r["confirmatory"]]))
    assert by[("one_step", "scheduled")]["confirmatory"] is False


# verdict_follows_hypothesis_matrix
def test_verdicts_follow_the_hypothesis_matrix():
    def a(cells):
        return [{"mode": m, "family": f, "confirmatory": True, "noninferior": v} for (m, f), v in cells.items()]
    every = {(m, f): True for m in e10.MODES for f in e10.FAMILIES_A}
    assert e10.verdict_h7a(a(every), inconclusive=False) == "supported"
    assert e10.verdict_h7a(a({**every, ("day_ahead", "pooled"): False, ("day_ahead", "always_conditioned"): False}),
                           inconclusive=False) == "partially supported"
    assert e10.verdict_h7a(a({k: False for k in every}), inconclusive=False) == "not supported"
    assert e10.verdict_h7a(a(every), inconclusive=True) == "inconclusive"

    def b(one, day):
        return [{"mode": "one_step", "family": "pooled", "confirmatory": True, "win": one},
                {"mode": "day_ahead", "family": "pooled", "confirmatory": True, "win": day}]
    assert e10.verdict_h7b(b(True, True), inconclusive=False) == "supported"
    assert e10.verdict_h7b(b(True, False), inconclusive=False) == "partially supported"
    assert e10.verdict_h7b(b(False, False), inconclusive=False) == "not supported"
    assert e10.verdict_h7b(b(True, True), inconclusive=True) == "inconclusive"


# A tiny stand-in for pi5rc_Benchmark.toy_frf (the fixed interface of the other unit), and stand-in black boxes.
def _tiny_world(seed, kind):
    rng = np.random.default_rng(seed)
    n = TINY.WARM + TINY.FIT + TINY.TEST
    hour = np.arange(n)
    day = hour // 24
    weekday = day % 7 < 5
    weather = 27 + 3 * np.cos(2 * np.pi * (hour % 24 - 15) / 24) + np.repeat(rng.normal(0, 1, n // 24 + 1), 24)[:n]
    schedule = ((hour % 24 >= 7) & (hour % 24 < 19) & weekday) if kind == "scheduled" else np.ones(n, bool)
    m = asm.memory(weather, math.exp(-1 / 25.0))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.8 * noise[t - 1] + rng.normal(0, 0.05)
    load = 1.0 + schedule * (0.2 * weather + 0.4 * m - 8.0).clip(0) + 0.3 + noise
    return {"weather": weather, "load": load, "hours": hour, "schedule": schedule.astype(float),
            "weekday": weekday.astype(float), "tau": 25.0, "d": 0.2, "g": 0.4, "active_fraction": 1.0, "kind": kind}


TINY = types.SimpleNamespace(WARM=168, FIT=24 * 50, TEST=24 * 21, VALIDATION=24 * 20)
TINY.toy_world = _tiny_world

CALLS = []


def _fake_baselines(campaign, name, mode, effective_seed, origins, *, groups=None, valid=None, **_):
    CALLS.append((name, mode, len(origins)))
    out = {}
    for g in groups:
        s = np.asarray(campaign.groups[g], float)
        targets = np.asarray(origins)[:, None] + np.arange(24)
        lag = targets - 1 if mode == "one_step" else targets - 24
        scale = {"persistence": 0.0, "lightgbm": 0.02, "dlinear": 0.2, "mlp_data_only_simple": 0.4}[name]
        out[g] = s[lag] + scale * np.random.default_rng(effective_seed).normal(size=targets.shape)
    return out


@pytest.fixture(scope="module")
def tiny_run():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e10, "_toy_module", lambda: TINY)
        patch.setattr(e10, "baseline_predictions", _fake_baselines)
        CALLS.clear()
        record = e10.run_e10("unused", toy_seeds=(1, 2), levels=("T",), draws=e10.draw_seeds()[:1])
        calls = list(CALLS)
    return record, calls


def test_run_e10_level_t_record(tiny_run):
    record, calls = tiny_run
    json.dumps(record)  # the record is JSON-native, as every other experiment record
    level = record["levels"]["T"]
    assert set(level["units"]) == {"always-1", "always-2", "scheduled-1", "scheduled-2"}
    assert level["families"]["pooled"] == ["always-1", "always-2", "scheduled-1", "scheduled-2"]
    assert level["families"]["always_conditioned"] == ["always-1", "always-2"]
    assert level["families"]["scheduled"] == ["scheduled-1", "scheduled-2"]
    for unit in level["units"].values():
        assert unit["test_origins"] == 21 and unit["validation_origins"] == 20
    for mode in e10.MODES:
        assert level["strongest_box"][mode]["box"] == "lightgbm"
        arms = level["nrmse"][mode]
        assert {e10.PRIMARY, e10.COMPARATOR_B, "persistence", *e10.BOXES} <= set(arms)
        assert set(arms[e10.PRIMARY]) >= {"pooled", "always_conditioned", "scheduled", "group", "lead1_pooled", "lead24_pooled"}
    assert {(r["mode"], r["family"]) for r in level["e10a"] if r["confirmatory"]} == {
        (m, f) for m in e10.MODES for f in e10.FAMILIES_A}
    assert all(r["box"] == "lightgbm" for r in level["e10a"])
    assert {(r["mode"], r["family"]) for r in level["e10b"] if r["confirmatory"]} == {(m, "pooled") for m in e10.MODES}
    assert level["verdict"]["H7a"] in e10.VERDICTS and level["verdict"]["H7b"] in e10.VERDICTS
    assert record["verdict"] == level["verdict"]
    assert level["blind"] is True
    explain = level["units"]["always-1"]["explain"]["day_ahead"]
    assert abs(sum(explain["covariance_share"].values()) - 1) < 1e-9
    # every black box was fit once per (draw, unit, mode) on the validation and test origins together
    boxes = [c for c in calls if c[0] != "persistence"]
    assert len(boxes) == 3 * 2 * 4 and all(c[2] == 41 for c in boxes)


def test_run_e10_assimilation_beats_its_own_base_on_autocorrelated_residuals(tiny_run):
    nrmse = tiny_run[0]["levels"]["T"]["nrmse"]["one_step"]
    assert nrmse[e10.PRIMARY]["pooled"] < nrmse[e10.COMPARATOR_B]["pooled"]


def test_a_failing_black_box_makes_the_level_inconclusive(monkeypatch):
    def failing(campaign, name, *args, **kwargs):
        if name == "dlinear":
            raise ImportError("torch missing")
        return _fake_baselines(campaign, name, *args, **kwargs)
    monkeypatch.setattr(e10, "_toy_module", lambda: TINY)
    monkeypatch.setattr(e10, "baseline_predictions", failing)
    record = e10.run_e10("unused", toy_seeds=(1,), levels=("T",), draws=e10.draw_seeds()[:1])
    level = record["levels"]["T"]
    assert level["box_failures"]["dlinear"]
    assert level["verdict"] == {"H7a": "inconclusive", "H7b": "inconclusive"}
    assert level["strongest_box"]["one_step"]["box"] == "lightgbm"


def test_report_rows_follow_the_expected_report_tables(tiny_run):
    tables = e10.report_rows(tiny_run[0])
    assert set(tables) == {"nrmse", "noninferiority", "win"}
    assert {"level", "mode", "arm", "pooled", "always_conditioned", "scheduled"} <= set(tables["nrmse"][0])
    assert {"level", "mode", "family", "comparator", "margin", "mean_differential", "holm_p", "noninferior"} <= set(tables["noninferiority"][0])
    assert {"level", "mode", "family", "comparison", "statistic", "holm_p", "interval", "win"} <= set(tables["win"][0])


def test_level_p_tests_each_case_alone_and_only_cases_with_20_origins_decide():
    def unit(n_test):
        return {"regime": "always_conditioned", "origins": {"validation": np.arange(5), "test": np.arange(n_test)}}
    units = {"Y1": unit(61), "N2": unit(25), "O5": unit(9)}
    families = e10.families_of(units)
    assert families == {"pooled": ("Y1", "N2"), "always_conditioned": ("Y1", "N2")}
    tested, decide_a, decide_b = e10.tested_families("P", units, families)
    assert tested == {"Y1": ("Y1",), "N2": ("N2",), "O5": ("O5",)}
    assert decide_a == decide_b == ("Y1", "N2")
    assert e10.tested_families("C", units, families) == (families, e10.FAMILIES_A, e10.FAMILIES_B)


def test_public_and_campus_contrasts_are_reported_as_not_blind():
    # v18, threats of (Exp. E9) to (Exp. E11): the campus and public test blocks were examined in exploratory runs
    # before the revision, so only the fresh toy seeds of level T carry blind evidence.
    assert e10.BLIND == {"T": True, "P": False, "C": False}


# noninferiority_rows_carry_block_bootstrap_interval
def test_noninferiority_rows_carry_the_declared_block_bootstrap_interval_of_the_mean_differential():
    families = {"pooled": ("w1", "w2", "w3"), "always_conditioned": ("w1", "w2"), "scheduled": ("w3",)}
    data = _family_data(0.05, 0.0)
    rows = e10.noninferiority_rows({"one_step": data[0], "day_ahead": data[0]}, {"one_step": data[1], "day_ahead": data[1]},
                                   {"one_step": data[2], "day_ahead": data[2]}, families, box="b")
    for r in rows:
        d = e10.differential(data[0], data[1], data[2], families[r["family"]])
        expected = e10.moving_block_interval(d, block=min(e10.BLOCK, len(d)), repetitions=e10.REPETITIONS, alpha=e10.ALPHA, seed=0)
        assert r["interval"] == pytest.approx(expected)
        assert r["interval"][0] <= r["mean_differential"] <= r["interval"][1]
