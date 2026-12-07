"""The public runner (odd/tasks/public-level.md, S35): E1, E2, E7 and the Annex 71 identification of one case, written as JSON
records under <product>/Results/public/<dataset>/<case>/ with a run-scale stamp.

Everything here is synthetic (the one-group case of tests/test_public_experiments.py, tiny fit settings): no data folder is read,
the case enters through the `loader` argument. The pool test runs the whole case with workers=2 and two draws, so a lambda or a
local function handed to a spawned worker would fail here, not at the declared scale."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from test_public_experiments import synthetic_case

from pi5rc_Benchmark import public_run
from pi5rc_Benchmark.public_identification import VERDICTS

REAL_CONFIG = Path(__file__).resolve().parents[1] / "pi5rc" / "public-config.json"
TINY = {"fit_kwargs": {"mu_grid": [1e-3], "max_nfev": 15}, "dlinear_params": {"epochs": 2}, "mlp_params": {"max_epochs": 5},
        "corrector_kwargs": {"max_epochs": 20}}


def make_product(tmp_path, root="no-datasets-here"):
    """A scratch product folder whose config is the real one with tiny settings for both scales (declared: two seeds, so the pool is used)."""
    config = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    config["datasets_root"] = root
    config["pilot"] = {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 2, **TINY}
    config["declared"] = {"seeds": [42, 1337], "repetitions": 1, "bootstrap_repetitions": 2, **TINY}
    product = tmp_path / "product"
    product.mkdir()
    (product / "public-config.json").write_text(json.dumps(config), encoding="utf-8")
    return product


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def loader_of(case):
    return lambda root, dataset, name: case  # lives in the parent: the workers never see it


@pytest.fixture(scope="module")
def annex(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("annex")
    product = make_product(tmp)
    timing = public_run.run_public_case(product, "annex71", "N2", pilot=False, workers=2, loader=loader_of(synthetic_case()))
    return tmp, product, timing, product / "Results" / "public" / "annex71" / "N2"


# ---- the config ----

def test_the_committed_config_declares_the_pilot_as_active_and_the_two_scales_of_the_spec():
    config = read(REAL_CONFIG)
    assert config["active"] == "pilot"
    assert config["pilot"] == {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10}
    assert config["declared"] == {"seeds": [42, 1337, 2026, 9999], "repetitions": 5, "bootstrap_repetitions": 100}
    assert "fit_kwargs" not in config["pilot"] and "max_nfev" not in json.dumps(config["pilot"])  # the real fit settings: a timing probe
    assert config["cases"] == {"annex71": ["N2", "O5"], "nzertf": ["Y1", "Y2"]}
    assert config["experiments"]["annex71"] == ["e1", "e2", "e7", "identification"]
    assert config["experiments"]["nzertf"] == ["e1", "e2", "e7"]
    assert config["baselines"] == ["persistence", "lightgbm", "dlinear", "mlp_data_only_simple"]
    assert config["datasets_root"] and not Path(config["datasets_root"]).is_absolute()


def test_a_call_without_arguments_never_starts_the_declared_scale(tmp_path):
    product = make_product(tmp_path)
    timing = public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(synthetic_case()))
    stamp = read(product / "Results/public/annex71/N2/run-scale.json")
    assert stamp["mode"] == "pilot" and stamp["seeds"] == [42] and stamp["repetitions"] == 1 and timing["e1"]["draws"] == 1


def test_the_command_line_runs_the_pilot_unless_declared_is_given(monkeypatch):
    calls = []
    monkeypatch.setattr(public_run, "run_public_case", lambda product, dataset, case, **kw: calls.append((dataset, case, kw)) or {})
    public_run.main(["--dataset", "annex71", "--case", "N2"])
    public_run.main(["--dataset", "nzertf", "--case", "Y1", "--declared", "--workers", "3", "--experiments", "e1,e2"])
    assert calls[0] == ("annex71", "N2", {"pilot": None, "workers": 1, "experiments": None})
    assert calls[1] == ("nzertf", "Y1", {"pilot": False, "workers": 3, "experiments": ("e1", "e2")})


# ---- one case end to end, with the spawn pool ----

def test_a_case_runs_end_to_end_with_two_workers_and_writes_every_record(annex):
    _, _, timing, folder = annex
    assert sorted(p.name for p in folder.iterdir()) == ["e1.json", "e2.json", "e7.json", "identification.json", "run-scale.json"]
    assert set(timing) == {"e1", "e2", "e7", "identification"}
    for name in ("e1", "e2", "e7"):
        record = read(folder / f"{name}.json")
        assert record["experiment"] == name and record["draws"] == 2 and record["seconds"] > 0
        assert "draws_by_arm" not in record


def test_the_records_keep_what_the_table_needs(annex):
    _, _, _, folder = annex
    e1, e2, e7, ident = (read(folder / f"{n}.json") for n in ("e1", "e2", "e7", "identification"))
    assert e1["mode"] == "one_step" and e2["mode"] == "day_ahead"
    for record in (e1, e2, e7):
        info = record["public"]
        assert set(info["origin_counts"]) == {"validation", "test"} and set(info["usable_hours"]) == {"train", "validation", "test"}
        assert set(info["origin_records"]) == {"validation", "test"}
        assert record["descriptive_only"] is True and "by_mode" not in record  # Annex 71: one mode
    assert set(e2["scores"]) == {"physics", "persistence", "lightgbm", "dlinear", "mlp_data_only_simple"}
    assert e2["parameter_counts"]["physics_identified"] > 0 and e2["parameter_counts"]["mlp_data_only_simple"]["S"] > 0
    assert {"physics", "hybrid", "blackbox"} <= set(e7["scores"])
    assert len(e2["origins"]) == e2["public"]["origin_counts"]["test"]
    assert ident["case"] == "N2" and ident["reference"]["g_eff_w_per_k"] == 107.0 and ident["verdict"] in VERDICTS
    assert ident["bootstrap"]["repetitions"] == 2 and ident["diagnostics"]["expectation"]


def test_the_stamp_holds_seconds_per_experiment_the_draws_the_scale_and_the_mode(annex):
    _, _, timing, folder = annex
    stamp = read(folder / "run-scale.json")
    assert stamp["mode"] == "declared" and stamp["seeds"] == [42, 1337] and stamp["repetitions"] == 1 and stamp["bootstrap_repetitions"] == 2
    assert stamp["dataset"] == "annex71" and stamp["case"] == "N2" and stamp["workers"] == 2
    assert set(stamp["experiments"]) == {"e1", "e2", "e7", "identification"}
    assert stamp["experiments"]["e1"]["draws"] == 2 and stamp["experiments"]["identification"]["draws"] == 2
    assert all(v["seconds"] > 0 for v in stamp["experiments"].values())
    assert stamp["experiments"]["e7"]["seconds"] == timing["e7"]["seconds"]


def test_nothing_is_written_outside_results_public(annex):
    tmp, product, _, _ = annex
    written = {p.relative_to(tmp).parts[:4] for p in tmp.rglob("*") if p.is_file()}
    assert all(parts[:4] == ("product", "Results", "public", "annex71") or parts == ("product", "public-config.json") for parts in written), written


def test_the_pool_result_equals_the_serial_one(annex, tmp_path):
    """The draws are deterministic in their own seed: the same records at one worker and at two."""
    _, _, _, folder = annex
    product = make_product(tmp_path)
    public_run.run_public_case(product, "annex71", "N2", pilot=False, workers=1, experiments=("e1",), loader=loader_of(synthetic_case()))
    serial = read(product / "Results/public/annex71/N2/e1.json")["scores"]
    pooled = read(folder / "e1.json")["scores"]
    assert {a: r["pooled"] for a, r in serial.items()} == pytest.approx({a: r["pooled"] for a, r in pooled.items()}, rel=1e-9)


def test_the_worker_code_has_no_lambda_or_local_function():
    """A lambda in the pool killed E8.c of the toy at declared scale: everything handed to a worker here is a module-level function."""
    assert "lambda" not in Path(public_run.__file__).read_text(encoding="utf-8")


def test_a_second_run_of_other_experiments_keeps_the_stamp_of_the_first_at_the_same_scale(annex):
    _, product, _, folder = annex
    public_run.run_public_case(product, "annex71", "N2", pilot=False, workers=1, experiments=("e1",), loader=loader_of(synthetic_case()))
    assert set(read(folder / "run-scale.json")["experiments"]) == {"e1", "e2", "e7", "identification"}


# ---- NZERTF, selection and refusals ----

def test_an_nzertf_case_keeps_the_per_mode_scores_and_writes_no_identification(tmp_path):
    product = make_product(tmp_path)
    case = synthetic_case("nzertf", test_days=12, outdoor_shift=22.0)
    public_run.run_public_case(product, "nzertf", "Y1", experiments=("e1",), loader=loader_of(case))
    folder = product / "Results/public/nzertf/Y1"
    assert sorted(p.name for p in folder.iterdir()) == ["e1.json", "run-scale.json"]
    e1 = read(folder / "e1.json")
    assert len(e1["by_mode"]) >= 2 and all("origins" in v and "scores" in v for v in e1["by_mode"].values())
    default = public_run.experiments_of(read(product / "public-config.json"), "nzertf")
    assert default == ("e1", "e2", "e7")


def test_identification_is_refused_for_nzertf_and_an_unknown_experiment_is_refused(tmp_path):
    product = make_product(tmp_path)
    case = synthetic_case("nzertf", test_days=12, outdoor_shift=22.0)
    with pytest.raises(ValueError, match="identification"):
        public_run.run_public_case(product, "nzertf", "Y1", experiments=("identification",), loader=loader_of(case))
    with pytest.raises(ValueError, match="e9"):
        public_run.run_public_case(product, "annex71", "N2", experiments=("e9",), loader=loader_of(synthetic_case()))
    assert not (product / "Results").exists()


def test_a_case_outside_the_config_is_refused(tmp_path):
    product = make_product(tmp_path)
    with pytest.raises(ValueError, match="Y1"):
        public_run.run_public_case(product, "annex71", "Y1", loader=loader_of(synthetic_case()))


# ---- a missing dataset folder (S36 B1) ----

def test_a_missing_dataset_folder_is_an_error_and_writes_nothing(tmp_path):
    product = make_product(tmp_path, root=str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError, match="absent"):
        public_run.run_public_case(product, "annex71", "N2")
    assert not (product / "Results").exists()


def test_run_public_checks_every_requested_dataset_before_it_runs_anything(tmp_path):
    root = tmp_path / "datasets"
    (root / public_run.DATASETS["annex71"]).mkdir(parents=True)  # annex71 is there, nzertf is not
    product = make_product(tmp_path, root=str(root))
    with pytest.raises(FileNotFoundError, match="nzertf"):
        public_run.run_public(product)
    assert not (product / "Results").exists()


def test_the_command_line_exits_non_zero_when_the_data_is_missing_and_writes_nothing(tmp_path):
    product = make_product(tmp_path, root=str(tmp_path / "absent"))
    src = str(Path(public_run.__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k != "FORGE_INPUT_DATASETS"}
    done = subprocess.run([sys.executable, "-m", "pi5rc_Benchmark.public_run", "--product", str(product), "--dataset", "annex71", "--case", "N2"],
                          cwd=tmp_path, env={**env, "PYTHONPATH": src}, capture_output=True, text=True)
    assert done.returncode != 0 and "absent" in done.stderr
    assert not (product / "Results").exists()
    done = subprocess.run([sys.executable, "-m", "pi5rc_Benchmark.public_run", "--product", str(product)],
                          cwd=tmp_path, env={**env, "PYTHONPATH": src}, capture_output=True, text=True)
    assert done.returncode != 0 and not (product / "Results").exists()


def mounted(tmp_path, name="mnt"):
    root = tmp_path / name / "owner" / "slug"
    for folder in public_run.DATASETS.values():
        (root / folder).mkdir(parents=True)
    return root


def test_the_mounted_directory_of_forge_input_datasets_is_the_data_root(tmp_path, monkeypatch):
    product = make_product(tmp_path, root=str(tmp_path / "absent"))
    config = public_run.configuration(product)
    root = mounted(tmp_path)
    monkeypatch.setenv("FORGE_INPUT_DATASETS", json.dumps({"owner/slug": str(root)}))
    assert public_run.data_root(product, config, "annex71") == root and public_run.data_root(product, config, "nzertf") == root
    seen = []

    def loader(datasets_root, dataset, case):
        seen.append(Path(datasets_root))
        return synthetic_case()

    monkeypatch.setattr(public_run, "load_public_case", loader)
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",))
    assert seen == [root]


def test_a_null_or_unusable_mount_falls_back_to_the_config_path_and_the_config_path_alone_still_works(tmp_path, monkeypatch):
    configured = tmp_path / "datasets"
    for folder in public_run.DATASETS.values():
        (configured / folder).mkdir(parents=True)
    product = make_product(tmp_path, root=str(configured))
    config = public_run.configuration(product)
    monkeypatch.setenv("FORGE_INPUT_DATASETS", json.dumps({"owner/slug": None}))
    assert public_run.data_root(product, config, "annex71") == configured.resolve()
    monkeypatch.setenv("FORGE_INPUT_DATASETS", json.dumps({"owner/slug": str(tmp_path / "nothing-here")}))
    assert public_run.data_root(product, config, "nzertf") == configured.resolve()
    monkeypatch.delenv("FORGE_INPUT_DATASETS")
    assert public_run.data_root(product, config, "annex71") == configured.resolve()


# ---- what a record and the stamp say about their run (S36 M2) ----

SCALE_FIELDS = {"mode", "seeds", "repetitions", "bootstrap_repetitions", "commit"}


def test_every_record_carries_its_scale_and_the_stamp_the_protocol_and_the_versions(annex):
    _, _, _, folder = annex
    for name in ("e1", "e2", "e7", "identification"):
        scale = read(folder / f"{name}.json")["scale"]
        assert set(scale) == SCALE_FIELDS
        assert scale["mode"] == "declared" and scale["seeds"] == [42, 1337] and scale["repetitions"] == 1 and scale["bootstrap_repetitions"] == 2
        assert scale["commit"] is None or len(scale["commit"]) >= 7
    stamp = read(folder / "run-scale.json")
    assert stamp["protocol"] == read(REAL_CONFIG)["protocol"] and stamp["commit"] == read(folder / "e1.json")["scale"]["commit"]
    assert stamp["python"].count(".") >= 2
    assert {"numpy", "scipy", "torch", "lightgbm"} <= set(stamp["libraries"]) and all(stamp["libraries"].values())


# ---- the remote contract (S36 M1) ----

def stub_run_one(monkeypatch, calls, after=None):
    def run(name, campaign, extras, common, workers, config, case):
        calls.append(name)
        if after:
            after()
        return {"scores": {}, "marker": name}, len(common["seeds"])

    monkeypatch.setattr(public_run, "_run_one", run)


def test_an_experiment_whose_record_matches_the_stamp_is_skipped_and_keeps_its_bytes(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    case = synthetic_case()
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(case))
    record = product / "Results/public/annex71/N2/e1.json"
    before = record.read_bytes()
    calls = []
    stub_run_one(monkeypatch, calls)
    timing = public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(case))
    assert calls == [] and record.read_bytes() == before
    assert timing["e1"] == read(product / "Results/public/annex71/N2/run-scale.json")["experiments"]["e1"]
    # another scale, or another experiment, is run
    public_run.run_public_case(product, "annex71", "N2", pilot=False, experiments=("e1",), loader=loader_of(case))
    assert calls == ["e1"]
    public_run.run_public_case(product, "annex71", "N2", pilot=False, experiments=("e1", "e2"), loader=loader_of(case))
    assert calls == ["e1", "e2"]


def test_a_record_of_other_code_is_not_skipped(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(synthetic_case()))
    monkeypatch.setattr(public_run, "code_commit", lambda: "0" * 40)
    calls = []
    stub_run_one(monkeypatch, calls)
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(synthetic_case()))
    assert calls == ["e1"]


def test_forge_run_units_selects_the_cases_and_an_unknown_unit_is_refused(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    calls = []
    stub_run_one(monkeypatch, calls)
    monkeypatch.setenv("FORGE_RUN_UNITS", json.dumps(["annex71/O5", "nzertf/Y2"]))
    out = public_run.run_public(product, experiments=("e1",), loader=loader_of(synthetic_case()))
    assert set(out) == {"annex71/O5", "nzertf/Y2"} and calls == ["e1", "e1"]
    assert sorted(p.name for p in (product / "Results/public").iterdir()) == ["annex71", "nzertf"]
    assert (product / "Results/public/annex71/O5/e1.json").exists() and not (product / "Results/public/annex71/N2").exists()
    monkeypatch.setenv("FORGE_RUN_UNITS", json.dumps(["annex71/N2", "annex71/N3"]))
    with pytest.raises(ValueError, match="annex71/N3"):
        public_run.run_public(product, experiments=("e1",), loader=loader_of(synthetic_case()))
    assert calls == ["e1", "e1"]


def test_a_session_deadline_stops_before_the_next_experiment_and_writes_partial_json_then_the_next_session_resumes(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORGE_RUN_UNITS", json.dumps(["annex71/N2", "annex71/O5"]))
    monkeypatch.setenv("FORGE_SESSION_DEADLINE", str(time.time() + 3600))
    calls, fired = [], []

    def expire():
        if len(calls) == 2 and not fired:  # the deadline arrives while the second experiment of the session runs
            fired.append(1)
            monkeypatch.setenv("FORGE_SESSION_DEADLINE", "1")

    stub_run_one(monkeypatch, calls, after=expire)
    argv = ["--product", str(product), "--experiments", "e1,e2,e7"]
    result = public_run.main(argv, loader=loader_of(synthetic_case()))
    assert calls == ["e1", "e2"] and set(result["annex71/N2"]) == {"e1", "e2"} and result["annex71/O5"] == {}
    assert read(tmp_path / "partial.json") == {"remaining": ["annex71/N2", "annex71/O5"]}
    stamp = read(product / "Results/public/annex71/N2/run-scale.json")
    assert set(stamp["experiments"]) == {"e1", "e2"} and not (product / "Results/public/annex71/N2/e7.json").exists()
    # session two: no deadline pressure, the first two records are kept and only the rest runs
    (tmp_path / "partial.json").unlink()
    monkeypatch.delenv("FORGE_SESSION_DEADLINE")
    calls.clear()
    result = public_run.main(argv, loader=loader_of(synthetic_case()))
    assert calls == ["e7", "e1", "e2", "e7"] and not (tmp_path / "partial.json").exists()
    assert set(result["annex71/N2"]) == {"e1", "e2", "e7"}


def test_a_deadline_already_past_runs_nothing_and_lists_every_unit_as_remaining(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORGE_RUN_UNITS", json.dumps(["nzertf/Y1", "annex71/N2"]))
    monkeypatch.setenv("FORGE_SESSION_DEADLINE", "1")
    calls = []
    stub_run_one(monkeypatch, calls)
    public_run.main(["--product", str(product), "--experiments", "e1"], loader=loader_of(synthetic_case()))
    assert calls == [] and read(tmp_path / "partial.json") == {"remaining": ["annex71/N2", "nzertf/Y1"]}  # the config's order of the cases


def test_the_shard_is_written_by_write_shard_under_the_runner_only(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORGE_RUN_UNITS", json.dumps(["annex71/N2"]))
    monkeypatch.delenv("FORGE_RUN_MODE", raising=False)
    args = ["--product", str(product), "--experiments", "e1"]
    public_run.main(args, loader=loader_of(synthetic_case()))
    assert not (tmp_path / "shard.json").exists()  # a local run stamps nothing
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    public_run.main(args, loader=loader_of(synthetic_case()))
    shard = read(tmp_path / "shard.json")
    assert shard["mode"] == "smoke" and shard["evidence"]["commit"] and shard["environment"]["device"]["kind"]
    runs = shard["runs"]
    assert runs["units"]["annex71/N2"]["e1"]["draws"] == 1 and runs["remaining"] == [] and runs["scale"]["mode"] == "pilot"
    assert runs["environment"]["python"] and "numpy" in runs["environment"]["libraries"]


def test_the_checkpoint_folder_of_the_draws_is_set_under_results_public_and_an_existing_one_is_kept(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    seen = []

    def run(name, campaign, extras, common, workers, config, case):
        seen.append(os.environ.get("PI5RC_CHECKPOINT_DIR"))
        return {"scores": {}}, 1

    monkeypatch.setattr(public_run, "_run_one", run)
    monkeypatch.delenv("PI5RC_CHECKPOINT_DIR", raising=False)
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(synthetic_case()))
    assert Path(seen[0]).resolve().is_relative_to((product / "Results" / "public").resolve())
    assert "PI5RC_CHECKPOINT_DIR" not in os.environ and not Path(seen[0]).exists()  # restored, and removed when the case is complete
    monkeypatch.setenv("PI5RC_CHECKPOINT_DIR", str(tmp_path / "mine"))
    public_run.run_public_case(product, "annex71", "N2", pilot=False, experiments=("e1",), loader=loader_of(synthetic_case()))
    assert seen[1] == str(tmp_path / "mine")


def test_records_are_written_atomically(tmp_path, monkeypatch):
    product = make_product(tmp_path)
    public_run.run_public_case(product, "annex71", "N2", experiments=("e1",), loader=loader_of(synthetic_case()))
    folder = product / "Results/public/annex71/N2"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    stub_run_one(monkeypatch, [])

    def broken(src, dst):
        raise OSError("killed between the write and the rename")

    monkeypatch.setattr(public_run.os, "replace", broken)
    with pytest.raises(OSError, match="killed"):
        public_run.run_public_case(product, "annex71", "N2", pilot=False, experiments=("e1",), loader=loader_of(synthetic_case()))
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # the old records intact, no half-written file or temporary left


# ---- S36 M5, m1, m3 ----

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_lightgbm_and_torch_are_declared_and_pinned_to_the_versions_the_pilot_ran_with():
    import importlib.metadata as metadata

    text = PYPROJECT.read_text(encoding="utf-8")
    dependencies = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    for name in ("lightgbm", "torch"):
        pin = f'"{name}=={metadata.version(name).split("+")[0]}"'
        assert pin in dependencies, (pin, dependencies)


def test_the_config_and_the_runner_name_protocol_v17():
    config = read(REAL_CONFIG)
    assert config["protocol"].endswith("-v17.md") and "v13" not in json.dumps(config) and "v15" not in json.dumps(config)
    # The protocol document named by the config belongs to the paper workspace and is not part of this release.
    assert "v13" not in Path(public_run.__file__).read_text(encoding="utf-8")


def test_the_public_modules_have_no_unused_import_or_variable():
    import shutil

    import pi5rc_Benchmark.public_identification as ident
    import pi5rc_Benchmark.public_table as table

    ruff = Path(sys.executable).parent / "ruff"
    exe = str(ruff) if ruff.exists() else shutil.which("ruff")
    if exe is None:
        pytest.skip("ruff is not installed")
    done = subprocess.run([exe, "check", "--select", "F401,F841", "--no-cache", public_run.__file__, ident.__file__, table.__file__], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
