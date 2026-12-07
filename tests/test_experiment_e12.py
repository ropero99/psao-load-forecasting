"""E12 of protocol v19: the assimilated forecast against the Kalman grey-box (pi5rc_Benchmark.experiment_e12).

Fast: synthetic rows for the decision logic, and the tiny stand-in toy worlds of the E10 tests with a short tau grid
and two optimizer starts for the end-to-end record; the declared campaign and the real datasets never run here."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pi5rc_Benchmark import experiment_e10 as e10
from pi5rc_Benchmark import experiment_e12 as e12

from test_experiment_e10 import TINY


def _row(meas, left, right, converged=True, tau=40.0, interval=(20.0, 60.0), e9_read=True):
    return {"assimilated": {m: left for m in e12.MODES}, "meas": meas, "memory_tau": 30.0, "assimilated_seconds": 1.0,
            "comparator": {"fit": {"converged": converged, "tau": tau, "seconds": 2.0, "starts": []},
                           "profile": {"interval": list(interval), "at_edge": False, "contiguous": True, "taus": [],
                                       "loglik": [], "converged": [], "seconds": 3.0} if converged else None,
                           "preds": {m: right for m in e12.MODES} if converged else None, "error": None},
            "e9": {"source": "stand-in", "read": e9_read}}


def _level(n_units, origins, left_offset, failed=(), regimes=None, seed=0):
    rng = np.random.default_rng(seed)
    units, rows = {}, {}
    for i in range(n_units):
        name = f"u{i}"
        meas = 3.0 + rng.normal(0, 0.5, (origins, 24))
        left = meas + left_offset + rng.normal(0, 0.05, meas.shape)
        right = meas + rng.normal(0, 0.05, meas.shape)
        regime = regimes[i] if regimes else "always_conditioned"
        units[name] = {"regime": regime, "origins": {"test": np.arange(origins)}}
        rows[name] = _row(meas, left, right, converged=name not in failed)
    return units, rows


# comparator_is_one_deterministic_draw
# margin_uses_comparator_nrmse
def test_e12a_rows_use_the_comparator_as_one_draw_and_its_nrmse_for_the_margin():
    units, rows = _level(3, 30, 0.02)
    rec = e12.level_record("T", units, rows)
    members = tuple(units)
    meas = {u: rows[u]["meas"] for u in members}
    comp = {u: rows[u]["comparator"]["preds"]["one_step"] for u in members}
    box_nrmse = e10.pooled_nrmse(comp, meas)
    m = float(np.mean(np.concatenate([meas[u].ravel() for u in members])))
    pooled = {(r["mode"], r["family"]): r for r in rec["e12a"]}[("one_step", "pooled")]
    assert pooled["box"] == e12.COMPARATOR
    assert pooled["box_test_nrmse"] == pytest.approx(box_nrmse)
    assert pooled["margin"] == pytest.approx(e10.noninferiority_margin(3, m, box_nrmse))
    d = sum(((rows[u]["assimilated"]["one_step"] - meas[u]) ** 2 - (comp[u] - meas[u]) ** 2).sum(axis=1) for u in members)
    assert pooled["mean_differential"] == pytest.approx(float(d.mean()))
    assert rec["nrmse"]["one_step"][e12.COMPARATOR]["pooled"] == pytest.approx(box_nrmse)


# holm_family_is_the_two_modes
def test_holm_family_is_the_two_modes_of_the_level_and_regime_rows_are_unadjusted():
    units, rows = _level(4, 30, 0.02, regimes=["always_conditioned", "always_conditioned", "scheduled", "scheduled"])
    rec = e12.level_record("C", units, rows)
    confirmatory = [r for r in rec["e12a"] if r["confirmatory"]]
    assert {(r["mode"], r["family"]) for r in confirmatory} == {(m, "pooled") for m in e12.MODES}
    assert [r["holm_p"] for r in confirmatory] == pytest.approx(e10.holm([r["p_noninferiority"] for r in confirmatory]))
    regime = [r for r in rec["e12a"] if r["family"] != "pooled"]
    assert regime and all(r["holm_p"] is None and r["noninferior"] is None for r in regime)
    assert rec["blind"] is False


# verdict_follows_hypothesis_matrix
def test_verdict_follows_the_hypothesis_matrix():
    def rows(one, day):
        return [{"mode": "one_step", "family": "pooled", "confirmatory": True, "noninferior": one},
                {"mode": "day_ahead", "family": "pooled", "confirmatory": True, "noninferior": day}]
    assert e12.verdict_h9(rows(True, True), inconclusive=False) == "supported"
    assert e12.verdict_h9(rows(True, False), inconclusive=False) == "partially supported"
    assert e12.verdict_h9(rows(False, False), inconclusive=False) == "not supported"
    assert e12.verdict_h9(rows(True, True), inconclusive=True) == "inconclusive"
    close = e12.level_record("T", *_level(3, 30, 0.02))
    far = e12.level_record("T", *_level(3, 30, 1.5, seed=1))
    assert close["verdict"] == {"H9": "supported"} and far["verdict"] == {"H9": "not supported"}
    few = e12.level_record("T", *_level(3, 12, 0.02))
    assert few["verdict"] == {"H9": "inconclusive"} and few["inconclusive_reasons"]["fewer_than_20_origins"]


# failed_fits_over_a_quarter_make_the_level_inconclusive
def test_comparator_failures_are_left_out_and_more_than_a_quarter_makes_the_level_inconclusive():
    one = e12.level_record("T", *_level(4, 30, 0.02, failed=("u3",)))  # exactly a quarter: still decides
    assert one["comparator_failures"] == ["u3"] and one["families"]["pooled"] == ["u0", "u1", "u2"]
    assert one["verdict"] == {"H9": "supported"} and one["units"]["u3"]["comparator_failed"]
    two = e12.level_record("T", *_level(4, 30, 0.02, failed=("u2", "u3")))
    assert two["verdict"] == {"H9": "inconclusive"} and two["inconclusive_reasons"]["comparator_failed_over_a_quarter"]


def test_level_p_decides_per_case_and_holm_runs_over_the_deciding_cases_and_modes():
    units, rows = _level(2, 30, 0.02)
    units["O5"] = {"regime": "always_conditioned", "origins": {"test": np.arange(9)}}
    meas = 3.0 + np.zeros((9, 24))
    rows["O5"] = _row(meas, meas + 0.01, meas)
    rec = e12.level_record("P", units, rows)
    assert rec["decision_family"] == ["u0", "u1"] and rec["units"]["O5"]["descriptive"]
    confirmatory = [r for r in rec["e12a"] if r["confirmatory"]]
    assert {(r["mode"], r["family"]) for r in confirmatory} == {(m, u) for m in e12.MODES for u in ("u0", "u1")}
    assert [r for r in rec["e12a"] if r["family"] == "O5"][0]["noninferior"] is None


# e9_reading_beside_the_comparator_tau
def test_e9_reading_sits_beside_the_comparator_tau_and_a_narrow_interval_where_it_withdraws_is_flagged():
    units, rows = _level(2, 30, 0.02)
    rows["u0"]["e9"] = {"source": "stand-in", "read": False}
    rows["u1"]["comparator"]["fit"]["loglik"] = -100.0
    rows["u1"]["comparator"]["profile"].update(loglik_max=-90.0, argmax_tau=4.0)
    rec = e12.level_record("C", units, rows)
    # a profile maximum above the four-start fit is reported, never silently replacing the fit (v19 threats)
    assert rec["fits"]["u1"]["profile_exceeds_fit"] is True and rec["fits"]["u1"]["profile_argmax_tau"] == 4.0
    assert rec["fits"]["u0"]["profile_exceeds_fit"] is False and rec["fits"]["u1"]["tau"] == 40.0
    assert rec["fits"]["u0"]["likelihood_not_licensed"] is True and rec["fits"]["u1"]["likelihood_not_licensed"] is False
    assert rec["e9_reading"]["u0"]["read"] is False
    saved = {"P": {"cases": [{"case": "Y1", "season": "heating", "role": "read", "read": True, "frequency": {"tau": 50.0}},
                             {"case": "Y1", "season": "cooling", "role": "read", "read": False, "frequency": None}]}}
    entry = e12._e9_from_record("P", "Y1", saved, "e9.json")
    assert entry["read"] is False and [d["season"] for d in entry["decisions"]] == ["heating", "cooling"]
    assert e12._e9_from_record("C", "S", saved)["source"] == "unavailable"


@pytest.fixture(scope="module")
def tiny_run():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e10, "_toy_module", lambda: TINY)
        patch.setattr(e12, "_e9_toy_reading", lambda seed, kind: {"source": "stand-in", "read": kind == "always"})
        record = e12.run_e12("unused", toy_seeds=(1,), levels=("T",), profile_taus=e12.asm.TAU_GRID[::20],
                             fixed_starts=(48.0,))
    return record


def test_run_e12_level_t_record(tiny_run):
    record = tiny_run
    json.dumps(record, allow_nan=False)  # JSON-native, NaN replaced by None
    level = record["levels"]["T"]
    assert set(level["units"]) == {"always-1", "scheduled-1"}
    assert level["families"]["pooled"] == ["always-1", "scheduled-1"]
    for mode in e12.MODES:
        assert {e12.PRIMARY, e12.COMPARATOR} == set(level["nrmse"][mode])
        assert {"pooled", "always_conditioned", "scheduled", "group", "lead1_pooled", "lead24_pooled"} <= set(
            level["nrmse"][mode][e12.COMPARATOR])
    assert {(r["mode"], r["family"]) for r in level["e12a"] if r["confirmatory"]} == {(m, "pooled") for m in e12.MODES}
    assert level["verdict"]["H9"] in e12.VERDICTS and record["verdict"] == level["verdict"]
    assert level["blind"] is True
    fit = level["fits"]["always-1"]
    assert fit["converged"] and len(fit["starts"]) == 2 and fit["starts"][1]["tau_start"] == 48.0
    assert fit["starts"][0]["tau_start"] == pytest.approx(fit["memory_tau_assimilated"])
    # on this coarse stand-in grid no value may fall inside the chi-square cut; the interval is then None
    assert fit["profile_interval"] is None or fit["profile_interval"][0] <= fit["profile_interval"][1]
    assert len(fit["profile"]["taus"]) == len(e12.asm.TAU_GRID[::20])
    assert fit["seconds"]["comparator_fit"] > 0 and fit["seconds"]["assimilated"] > 0
    assert level["e9_reading"]["always-1"]["read"] is True and level["e9_reading"]["scheduled-1"]["read"] is False
    tables = e12.report_rows(record)
    assert set(tables) == {"nrmse", "noninferiority", "time_constant"}
    assert {"level", "mode", "arm", "pooled", "fitting_seconds_per_group"} <= set(tables["nrmse"][0])
    assert {"level", "mode", "margin", "mean_differential", "holm_p", "noninferior"} <= set(tables["noninferiority"][0])
    assert {"level", "unit", "comparator_tau", "profile_interval", "e9_read"} <= set(tables["time_constant"][0])


def test_campus_and_public_contrasts_are_reported_as_not_blind():
    # v19 threats of (Exp. E12): the campus test block and the public test origins were examined before the revision.
    assert e12.BLIND == {"T": True, "P": False, "C": False}
    assert list(e12.TOY_SEEDS) == list(range(93200, 93212))


# fit_is_the_global_maximum_of_starts_and_profile
def test_comparator_refits_from_the_profile_maximum_when_it_beats_the_starts(monkeypatch):
    """v21: the fit is the highest likelihood among the four starts and the best profile point, re-optimised from
    there; the forecasts and the reported profile use that fit."""
    calls = {}
    start_fit = {"converged": True, "loglik": -100.0, "tau": 985.0, "theta": [6.9, 0.1, -2, -2, -2]}
    refined = {"converged": True, "loglik": -80.0, "tau": 3.7, "theta": [1.3, 0.1, -2, -2, -2]}
    monkeypatch.setattr(e12.kg, "problem", lambda *a, **k: {"t0": 0})
    monkeypatch.setattr(e12.kg, "fit", lambda prob, starts, **k: dict(start_fit))

    def fake_profile(prob, best, taus):
        calls.setdefault("profiled", []).append(best["loglik"])
        top = max(-82.0, best["loglik"])
        return {"loglik_max": top, "argmax_tau": 3.7, "argmax_theta": [1.3, 0.1, -2, -2, -2], "interval": [3.5, 4.0]}
    monkeypatch.setattr(e12.kg, "profile", fake_profile)
    monkeypatch.setattr(e12.kg, "refine", lambda prob, fit, theta0, **k: dict(refined, starts=fit.get("starts", []), refined_from_profile=True))
    monkeypatch.setattr(e12.kg, "forecasts", lambda params, *a, **k: calls.setdefault("forecast_tau", params["tau"]))
    unit = {"campaign": type("C", (), {"groups": {"S": np.ones(10)}})(), "group": "S", "valid": None, "inputs": np.ones(10),
            "calendar": np.ones((10, 1)), "fit_mask": np.ones(10, bool), "origins": {"test": np.array([0])}}
    out = e12.comparator_arm(unit, 40.0, profile_taus=[1.0, 10.0])
    assert out["fit"]["tau"] == 3.7 and out["fit"]["refined_from_profile"] is True
    assert calls["forecast_tau"] == 3.7
    assert calls["profiled"] == [-100.0, -80.0]  # the reported profile is recomputed around the refined fit


# fit_is_the_global_maximum_of_starts_and_profile
def test_comparator_keeps_the_start_fit_when_the_profile_does_not_beat_it(monkeypatch):
    start_fit = {"converged": True, "loglik": -100.0, "tau": 40.0, "theta": [3.7, 0.1, -2, -2, -2]}
    monkeypatch.setattr(e12.kg, "problem", lambda *a, **k: {"t0": 0})
    monkeypatch.setattr(e12.kg, "fit", lambda prob, starts, **k: dict(start_fit))
    monkeypatch.setattr(e12.kg, "profile", lambda prob, best, taus: {"loglik_max": -100.0, "argmax_tau": 40.0,
                                                                     "argmax_theta": start_fit["theta"], "interval": [20, 60]})
    monkeypatch.setattr(e12.kg, "refine", lambda *a, **k: pytest.fail("no refit when the profile does not beat the fit"))
    monkeypatch.setattr(e12.kg, "forecasts", lambda params, *a, **k: None)
    unit = {"campaign": type("C", (), {"groups": {"S": np.ones(10)}})(), "group": "S", "valid": None, "inputs": np.ones(10),
            "calendar": np.ones((10, 1)), "fit_mask": np.ones(10, bool), "origins": {"test": np.array([0])}}
    out = e12.comparator_arm(unit, 40.0, profile_taus=[1.0, 10.0])
    assert out["fit"]["tau"] == 40.0 and out["fit"].get("refined_from_profile") is False


# fit_is_the_global_maximum_of_starts_and_profile
def test_the_record_reports_refitted_units_with_both_time_constants():
    """v21: the units refitted from the profile point are reported with both time constants."""
    row = {"comparator": {"fit": {"converged": True, "tau": 3.9, "loglik": -80.0, "refined_from_profile": True,
                                  "start_fit": {"tau": 985.0, "loglik": -100.0}, "starts": [], "seconds": 1.0},
                          "profile": None, "error": None},
           "assimilated_seconds": 1.0, "memory_tau": 40.0}
    summary = e12._fit_summary(row)
    assert summary["refined_from_profile"] is True
    assert summary["start_fit_tau"] == 985.0 and summary["tau"] == 3.9
    plain = {"comparator": {"fit": {"converged": True, "tau": 40.0, "loglik": -50.0, "refined_from_profile": False,
                                    "starts": [], "seconds": 1.0}, "profile": None, "error": None},
             "assimilated_seconds": 1.0, "memory_tau": 40.0}
    assert e12._fit_summary(plain)["refined_from_profile"] is False
    assert e12._fit_summary(plain)["start_fit_tau"] is None
