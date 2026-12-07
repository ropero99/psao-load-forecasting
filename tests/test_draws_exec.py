"""M2: the draw-level executor: same results as serial, in draw order, in separate spawned processes."""

import os

import numpy as np

from pi5rc_Benchmark.draws_exec import map_draws


def _body(ctx, draw):
    rng = np.random.default_rng(draw["effective_seed"])
    return {"pid": os.getpid(), "value": float(rng.normal()) + ctx["offset"], "seed": draw["effective_seed"]}


DRAWS = [{"effective_seed": s} for s in (5, 3, 9, 1, 7)]


def test_parallel_equals_serial_and_keeps_the_draw_order():
    ctx = {"offset": 2.0}
    serial = map_draws(_body, ctx, DRAWS, workers=1)
    parallel = map_draws(_body, ctx, DRAWS, workers=3)
    assert [r["seed"] for r in parallel] == [5, 3, 9, 1, 7]
    assert [r["value"] for r in parallel] == [r["value"] for r in serial]


def test_workers_are_other_processes_and_serial_stays_in_this_one():
    ctx = {"offset": 0.0}
    assert {r["pid"] for r in map_draws(_body, ctx, DRAWS, workers=1)} == {os.getpid()}
    assert os.getpid() not in {r["pid"] for r in map_draws(_body, ctx, DRAWS, workers=2)}


def test_a_failing_draw_surfaces_instead_of_being_dropped():
    import pytest

    with pytest.raises(ZeroDivisionError):
        map_draws(_boom, {}, DRAWS, workers=2)


def _boom(ctx, draw):
    return 1 / 0


def _threads(ctx, draw):
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def _blas_threads(ctx, draw):
    import numpy  # noqa: F401  (loads the BLAS library whose pool is measured)
    from threadpoolctl import threadpool_info

    return [lib["num_threads"] for lib in threadpool_info()]


def test_workers_start_with_single_thread_blas_before_numpy_is_imported():
    import pytest

    pytest.importorskip("threadpoolctl")
    out = map_draws(_blas_threads, {}, DRAWS, workers=2)
    assert all(set(r) <= {1} for r in out)
    assert all(set(r.values()) == {"1"} for r in map_draws(_threads, {}, DRAWS, workers=2))


def test_the_parent_environment_is_restored_after_the_pool():
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    map_draws(_threads, {}, DRAWS, workers=2)
    assert {k: os.environ.get(k) for k in names} == before


def _counting(ctx, draw):
    with open(ctx["log"], "a") as fh:
        fh.write(f"{draw['effective_seed']}\n")
    if ctx.get("fail_on") == draw["effective_seed"] and not os.path.exists(ctx["log"] + ".armed"):
        open(ctx["log"] + ".armed", "w").close()
        raise RuntimeError("simulated crash")
    return {"value": draw["effective_seed"] * 2}


def test_checkpoints_reuse_finished_draws_and_survive_a_crash(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("PI5RC_CHECKPOINT_DIR", str(tmp_path / "ck"))
    ctx = {"log": str(tmp_path / "calls.txt"), "fail_on": 9}
    with pytest.raises(RuntimeError):
        map_draws(_counting, ctx, DRAWS, workers=1)  # seeds 5, 3 are done, 9 crashes
    first = (tmp_path / "calls.txt").read_text().split()
    assert first == ["5", "3", "9"]
    out = map_draws(_counting, ctx, DRAWS, workers=1)
    assert [r["value"] for r in out] == [10, 6, 18, 2, 14]
    assert (tmp_path / "calls.txt").read_text().split()[3:] == ["9", "1", "7"]  # 5 and 3 were not recomputed
    again = map_draws(_counting, ctx, DRAWS, workers=2)
    assert [r["value"] for r in again] == [10, 6, 18, 2, 14] and len((tmp_path / "calls.txt").read_text().split()) == 6


def test_without_the_variable_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("PI5RC_CHECKPOINT_DIR", raising=False)
    map_draws(_counting, {"log": str(tmp_path / "calls.txt")}, DRAWS, workers=1)
    assert list(tmp_path.iterdir()) == [tmp_path / "calls.txt"]


def _window(ctx, draw):
    return {"window": draw.get("window"), "tag": ctx["tag"]}


def test_the_checkpoint_name_separates_windows_contexts_and_datasets(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_CHECKPOINT_DIR", str(tmp_path / "ck"))
    same_seed = [{"effective_seed": 7, "window": w} for w in ("full", "first_80", "last_80")]
    out = map_draws(_window, {"tag": "alternative", "a": np.arange(3)}, same_seed, workers=1)
    assert [r["window"] for r in out] == ["full", "first_80", "last_80"]  # one seed, three windows, three results
    other = map_draws(_window, {"tag": "nominal", "a": np.arange(3)}, same_seed, workers=1)
    assert {r["tag"] for r in other} == {"nominal"}  # another context never reads the first one's files
    changed = map_draws(_window, {"tag": "alternative", "a": np.arange(4)}, same_seed[:1], workers=1)
    assert changed[0]["tag"] == "alternative" and len(list((tmp_path / "ck").glob("*.pkl"))) == 7
