"""Wiring of experiments E9 to E11 of protocol v18 into the full runner."""
import json

from pi5rc_Benchmark import full


def test_order_appends_e9_to_e11_after_e8():
    assert full.ORDER[8:11] == ("e9", "e10", "e11")
    assert full.ORDER[:8] == ("e0", "e1", "e2", "e3", "e4", "e6", "e7", "e8")


def test_run_full_dispatches_e9_to_e11_with_the_datasets_root_and_feeds_e10_into_e11(tmp_path, monkeypatch):
    calls = {}

    def fake_e9(root, *, workers=1):
        calls["e9"] = root
        return {"experiment": "E9", "verdict": "supported"}

    def fake_e10(root, *, workers=1, draws=None):
        calls["e10"] = (root, len(draws))
        return {"experiment": "E10", "verdict": "supported", "levels": {}}

    def fake_e11(e10):
        calls["e11"] = e10["experiment"]
        return {"experiment": "E11", "verdict": None}

    monkeypatch.setattr(full, "run_e9", fake_e9)
    monkeypatch.setattr(full, "run_e10", fake_e10)
    monkeypatch.setattr(full, "run_e11", fake_e11)
    scale = {"seeds": [42, 1337], "repetitions": 2, "bootstrap_repetitions": 10}
    timing = full.run_full(tmp_path, campaign=None, calendar=None, scale=scale, experiments=("e9", "e10", "e11"),
                           results="Results/full-v18", datasets_root="DATA")
    assert calls == {"e9": "DATA", "e10": ("DATA", 4), "e11": "E10"}
    assert {k: v["draws"] for k, v in timing.items()} == {"e9": 1, "e10": 4, "e11": 1}
    written = json.loads((tmp_path / "Results/full-v18/e10.json").read_text())
    assert written["verdict"] == "supported" and written["draws"] == 4


def test_without_a_datasets_root_the_default_order_keeps_the_v17_experiments_and_warns(tmp_path, monkeypatch):
    called = []
    for name in ("run_e9", "run_e10", "run_e11"):
        monkeypatch.setattr(full, name, lambda *a, _n=name, **k: called.append(_n) or {})
    monkeypatch.setattr(full, "run_e8", lambda *a, **k: {"experiment": "E8"})
    import pytest

    with pytest.warns(UserWarning, match=r"E9 to E1[34] need the datasets root"):
        timing = full.run_full(tmp_path, campaign=None, calendar=None,
                               scale={"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10},
                               experiments=("e8", "e9", "e10", "e11"), results="Results/x")
    assert called == [] and list(timing) == ["e8"]
