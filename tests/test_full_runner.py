"""T6a: the runner of the full experiment (protocol v09): E0 first, its gate read by E8, labels of v09."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.full import LABELS, relabel, run_full
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_relabel_renames_keys_only_and_leaves_values_alone():
    record = {"contrasts": {"H3a": {"p": 1}, "H3c": 2}, "verdicts": {"H3a": "H3a supported"}, "other": {"H3d": 3}}
    out = relabel("e3", record)
    assert set(out["contrasts"]) == {"E3.a", "E3.c"} and out["verdicts"] == {"E3.a": "H3a supported"} and "E3.d" in out["other"]
    assert LABELS["e4"]["PC4"] == "E4.pc" and LABELS["e7"]["H7c"] == "E7.c" and LABELS["e6"]["H6b"] == "E6.b"
    assert relabel("e1", {"H3a": 1}) == {"H3a": 1}


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_run_full_runs_e0_first_and_hands_its_gate_to_e8(tmp_path):
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    scale = {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 20}
    order = []
    run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e8", "e0"), workers=1,
             fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20}, on_start=order.append, allow_seed_sensitive=True)
    assert order == ["e0", "e8"]  # E0 runs first whatever the order asked for
    e0 = json.loads((tmp_path / "Results/full/e0.json").read_text())
    e8 = json.loads((tmp_path / "Results/full/e8.json").read_text())
    assert set(e0["groups"]) == {"S", "A", "C", "L"}
    expected = {g: e0["groups"][g]["verdict"] == "gate passed" for g in "SL"}
    assert {g: e8["groups"][g]["gate"] for g in "SL"} == expected
    stamp = json.loads((tmp_path / "Results/full/run-scale.json").read_text())
    assert stamp["workers"] == 1 and stamp["seeds"] == [42] and set(stamp["experiments"]) == {"e0", "e8"}


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_resume_skips_what_is_recorded_at_this_scale_and_reruns_e0(tmp_path):
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    scale = {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 20}
    kw = {"workers": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 20}, "allow_seed_sensitive": True}
    run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e0", "e8"), **kw)
    started = []
    run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e0", "e8"), resume=True, on_start=started.append, **kw)
    assert started == ["e0"]
    other = {**scale, "repetitions": 2}
    started.clear()
    run_full(tmp_path, campaign, load_calendar(CALENDAR), other, experiments=("e0", "e8"), resume=True, on_start=started.append, **kw)
    assert started == ["e0", "e8"]  # the record carries its scale: another scale is recomputed


def test_results_folder_is_configurable(tmp_path):
    import numpy as np
    from pi5rc_Benchmark.full import _finished

    assert _finished(tmp_path, "e1", {"seeds": [1], "repetitions": 1}, "Results/full-cu-bems") is None


def test_the_cli_accepts_the_timing_probe_options():
    import subprocess, sys

    out = subprocess.run([sys.executable, "-m", "pi5rc_Benchmark.full", "--help"], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1] / "src")
    assert out.returncode == 0 and "--repetitions" in out.stdout and "--results" in out.stdout and "--dataset" in out.stdout


def test_a_gate_dependent_run_without_e0_warns():
    import warnings

    import numpy as np
    from types import SimpleNamespace

    campaign = SimpleNamespace()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            run_full("/tmp/none", campaign, {}, {"seeds": [1], "repetitions": 1, "bootstrap_repetitions": 1}, experiments=("e8",), workers=1)
        except Exception:
            pass  # the experiment itself cannot run on an empty campaign; only the warning matters here
    assert any("gate G0" in str(w.message) for w in caught)


def test_resume_refuses_a_record_from_other_code(tmp_path):
    import json

    from pi5rc_Benchmark.full import RESULTS, _finished, code_stamp

    folder = tmp_path / RESULTS
    folder.mkdir(parents=True)
    common = {"seeds": [1], "repetitions": 1}
    (folder / "e1.json").write_text(json.dumps({"draws": 1, "seconds": 1.0, "code_stamp": "0000000000"}))
    assert _finished(tmp_path, "e1", common, RESULTS) is None
    (folder / "e1.json").write_text(json.dumps({"draws": 1, "seconds": 1.0, "code_stamp": code_stamp()}))
    assert _finished(tmp_path, "e1", common, RESULTS) is not None
    (folder / "e1.json").write_text(json.dumps({"draws": 1, "seconds": 1.0}))  # legacy record without a stamp
    assert _finished(tmp_path, "e1", common, RESULTS) is not None


def test_resume_refuses_a_record_of_another_scale_or_dataset(tmp_path):
    import json

    from pi5rc_Benchmark.full import RESULTS, _finished, code_stamp

    folder = tmp_path / RESULTS
    folder.mkdir(parents=True)
    common = {"seeds": [1], "repetitions": 1, "bootstrap_repetitions": 10}
    record = {"draws": 1, "seconds": 1.0, "code_stamp": code_stamp(), "dataset": "campus", "scale": common}
    (folder / "e1.json").write_text(json.dumps(record))
    assert _finished(tmp_path, "e1", common, RESULTS, "campus") is not None
    assert _finished(tmp_path, "e1", common, RESULTS, "cu-bems") is None
    assert _finished(tmp_path, "e1", {**common, "bootstrap_repetitions": 2000}, RESULTS, "campus") is None


def test_a_seed_sensitive_physics_fit_stops_the_run_after_e0(tmp_path, monkeypatch):
    import pytest
    from pi5rc_Benchmark import full
    from pi5rc_Benchmark.seed_check import SeedSensitive

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    monkeypatch.setattr(full, "physics_seed_sensitivity", lambda *a, **k: {"above_1_percent": True, "max_over_all": 0.05, "max_relative_spread": {}, "seeds": [], "threshold": 0.01})
    scale = {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10}
    with pytest.raises(SeedSensitive):
        run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e0", "e8"), workers=1)
    assert (tmp_path / "Results/full/e0.json").exists() and not (tmp_path / "Results/full/e8.json").exists()
    run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e0",), workers=1, allow_seed_sensitive=True)


def test_per_draw_fits_continue_a_seed_sensitive_run_with_the_seeded_cache(tmp_path, monkeypatch):
    import os

    from pi5rc_Benchmark import full

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    monkeypatch.setattr(full, "physics_seed_sensitivity", lambda *a, **k: {"above_1_percent": True, "max_over_all": 0.5, "max_relative_spread": {}, "seeds": [], "threshold": 0.01})
    seen = []
    scale = {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10}
    run_full(tmp_path, campaign, load_calendar(CALENDAR), scale, experiments=("e0", "e8"), workers=1, per_draw_fits=True,
             fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20}, on_start=lambda n: seen.append((n, os.environ.get("PI5RC_FIT_CACHE_SEEDED"))))
    assert seen == [("e0", None), ("e8", "1")]  # the seed enters the key from E1 on, the run does not stop
    e0 = json.loads((tmp_path / "Results/full/e0.json").read_text())
    assert e0["physics_seed_sensitivity"]["fit_sharing"].startswith("per draw") and (tmp_path / "Results/full/e8.json").exists()
    assert "PI5RC_FIT_CACHE_SEEDED" not in os.environ
