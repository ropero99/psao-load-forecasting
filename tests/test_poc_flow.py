"""The proof-of-concept flow writes what each step declares, from stubbed drivers (no experiment runs)."""

import json
from pathlib import Path

import pytest

from pi5rc import __steps__
from pi5rc_Benchmark import poc

REAL_PRODUCT = Path(__file__).parents[1] / "pi5rc"


@pytest.fixture()
def product(tmp_path, monkeypatch):
    (tmp_path / "poc-config.json").write_text((REAL_PRODUCT / "poc-config.json").read_text())
    monkeypatch.setattr(poc, "datasets_root", lambda _p: REAL_PRODUCT.parents[0] / "datasets")
    seen = {}

    def forecast(campaign, calendar, mode, **kw):
        seen["scale"] = kw
        terms = {"data": 1.0, "physics": 0.5, "prior": 0.25, "spectral": 0.0}
        return {"scores": {"physics": {"pooled": 10.0}, "persistence": {"pooled": 20.0}}, "term_values": {"S": [terms]}, "significance": [{"group": "S", "left": "physics", "right": "persistence", "p_value": 0.01}]}

    monkeypatch.setattr(poc, "run_forecast_experiment", forecast)
    monkeypatch.setattr(poc, "run_e3", lambda *a, **k: {"scores": {"full": 5.0, "free_head": 6.0, "no_prior": 5.5, "aggregate": 9.0}, "contrasts": {"H3a": {"p_value": 0.2}}, "verdicts": {"H3a": "not supported"}})
    monkeypatch.setattr(poc, "run_e4", lambda *a, **k: {"verdict": "supported", "tolerance_pct": 5.0, "off_ratio_limit": 0.1, "H4a": {"rows": {"A": {"rho_c@-30min": {"mean_movement_pct": -3.0}}}}, "H4c": {"rows": {"A": {"all": {"ratio": 0.02}}}}})
    monkeypatch.setattr(poc, "run_e6", lambda *a, **k: {"arms": {"eta": {"nrmse": 1.0, "band_error": 2.0}, "eta_zero": {"nrmse": 1.1, "band_error": 3.0}}, "H6a": {"p_value": 0.1}, "H6b": {"p_value": 0.3}, "verdict": "inconclusive"})
    monkeypatch.setattr(poc, "run_e7", lambda *a, **k: {"scores": {"physics": {"pooled": 5.0}, "hybrid": {"pooled": 4.0}, "blackbox": {"pooled": 7.0}}, "contrasts": {"H7a": {"p_value": 0.5}, "H7b": {"p_value": 0.5}}, "H7a": False, "H7b": False, "verdict": "not supported"})
    return tmp_path, seen


def test_flow_steps_write_every_declared_product(product):
    path, seen = product
    poc.generate(path)
    poc.run_arms(path, pilot=True)
    poc.metrics(path)
    poc.significance(path)
    poc.report(path)
    for step in __steps__.values():
        for produced in (p for p in step["produces"] if not p.startswith("Notebooks/")):
            assert (path / produced).exists(), produced
    assert seen["scale"]["seeds"] == [42] and seen["scale"]["repetitions"] == 1
    timing = json.loads((path / "Results/timing.json").read_text())
    assert timing["schema"] == 2 and {m["arm"] for m in timing["measurements"]} == set(poc.EXPERIMENTS)
    assert timing["scales"]["poc"]["seeds"] == 1 and timing["scales"]["full"]["seeds"] == 20
    assert all(m["unit"] == "epoch" and m["device"] == "cpu" for m in timing["measurements"])
    summary = json.loads((path / "Results/summary.json").read_text())
    assert sorted(summary["verdicts"]) == sorted(poc.EXPERIMENTS) and len(summary["contrasts"]) == 7
    assert summary["terms"]["prior_share"] == 0.25 / 1.75


def test_declared_scale_is_the_protocol_scale(tmp_path):
    config = json.loads((REAL_PRODUCT / "poc-config.json").read_text())
    assert poc.scale(config, pilot=False) == {"seeds": [42, 1337, 2026, 9999], "repetitions": 5, "bootstrap_repetitions": 2000}


def test_conclusions_change_with_the_numbers(product):
    path, _ = product
    poc.generate(path)
    poc.run_arms(path, pilot=True)
    poc.metrics(path)
    poc.significance(path)
    poc.report(path)
    record = json.loads((path / "Results/summary.json").read_text())
    first = poc.conclusions(record)
    assert set(first) == {"E1", "E2", "E3", "E4", "E6", "E7", "terms"}
    record["scores"]["e1"]["physics"] += 50.0
    assert poc.conclusions(record)["E1"] != first["E1"]
    assert "lower" in first["E1"] and "not lower" in poc.conclusions(record)["E1"]


def test_a_step_run_without_arguments_uses_the_pilot_scale(product):
    path, seen = product
    poc.generate(path)
    poc.run_arms(path)
    assert seen["scale"]["seeds"] == [42] and seen["scale"]["repetitions"] == 1


def test_reuse_returns_without_recomputing_only_at_the_same_scale(product):
    path, seen = product
    poc.generate(path)
    poc.run_arms(path, pilot=True)
    first = dict(seen)
    seen.clear()
    poc.run_arms(path, pilot=True, reuse=True)
    assert not seen  # nothing was recomputed
    poc.run_arms(path, pilot=False, reuse=True)  # another scale: it runs
    assert seen and first
