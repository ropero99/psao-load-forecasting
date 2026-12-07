"""Wiring of experiments E12 and E13 of protocol v21 into the full runner."""
import json

import pytest

from pi5rc_Benchmark import full


def test_order_appends_e12_and_e13_after_e11():
    assert full.ORDER[8:13] == ("e9", "e10", "e11", "e12", "e13")  # v23 appends e14 after them


def test_run_full_dispatches_e12_once_and_e13_with_the_declared_draws(tmp_path, monkeypatch):
    calls = {}

    def fake_e12(root, *, workers=1):
        calls["e12"] = root
        return {"experiment": "E12", "verdict": {"H9": "supported"}, "levels": {}}

    def fake_e13(root, *, workers=1, draws=None):
        calls["e13"] = (root, len(draws))
        return {"experiment": "E13", "verdict": None, "levels": {}}

    monkeypatch.setattr(full, "run_e12", fake_e12)
    monkeypatch.setattr(full, "run_e13", fake_e13)
    scale = {"seeds": [42, 1337], "repetitions": 2, "bootstrap_repetitions": 10}
    timing = full.run_full(tmp_path, campaign=None, calendar=None, scale=scale, experiments=("e12", "e13"),
                           results="Results/full-v21", datasets_root="DATA")
    assert calls == {"e12": "DATA", "e13": ("DATA", 4)}
    assert {k: v["draws"] for k, v in timing.items()} == {"e12": 1, "e13": 4}
    written = json.loads((tmp_path / "Results/full-v21/e12.json").read_text())
    assert written["verdict"] == {"H9": "supported"} and written["draws"] == 1


def test_without_a_datasets_root_e12_and_e13_are_skipped_with_a_warning(tmp_path, monkeypatch):
    called = []
    for name in ("run_e12", "run_e13"):
        monkeypatch.setattr(full, name, lambda *a, _n=name, **k: called.append(_n) or {})
    monkeypatch.setattr(full, "run_e8", lambda *a, **k: {"experiment": "E8"})
    with pytest.warns(UserWarning, match="need the datasets root"):
        timing = full.run_full(tmp_path, campaign=None, calendar=None,
                               scale={"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10},
                               experiments=("e8", "e12", "e13"), results="Results/x")
    assert called == [] and list(timing) == ["e8"]
