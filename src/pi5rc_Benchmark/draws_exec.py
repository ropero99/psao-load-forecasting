"""Draw-level executor of the local parallel run (protocol v09, S1: 4 seeds x 5 repetitions run in
independent local processes under the operator's exception to the 20-minute placement rule).

`map_draws(fn, ctx, draws, workers)` calls `fn(ctx, draw)` once per draw and returns the results in draw
order. With workers = 1 it runs in this process (the serial reference); otherwise each draw runs in a
spawned worker process that received `ctx` once through the pool initializer. `fn` must be a module-level
function. Never used inside `python -I -c`: spawn needs an importable main module, which is why the
earlier Pool inside `-c` deadlocked. A failing draw raises; none is dropped. Each draw is deterministic in
its own effective seed, so the result does not depend on the number of workers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import multiprocessing
import os
import pickle
from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor

_CTX = None


THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _init(ctx):
    global _CTX
    _CTX = ctx


CHECKPOINT_VARIABLE = "PI5RC_CHECKPOINT_DIR"


def _feed(digest, obj):
    """Feed a structural description of `obj` to the digest: arrays by bytes, containers recursively, the rest by repr."""
    if isinstance(obj, np.ndarray):
        digest.update(f"nd{obj.dtype}{obj.shape}".encode())
        digest.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, dict):
        digest.update(b"{")
        for key in sorted(obj, key=repr):
            digest.update(repr(key).encode())
            _feed(digest, obj[key])
        digest.update(b"}")
    elif isinstance(obj, (list, tuple)):
        digest.update(b"[")
        for item in obj:
            _feed(digest, item)
        digest.update(b"]")
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        _feed(digest, {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})
    else:
        digest.update(repr(obj).encode())


def digest_of(obj):
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()[:16]


def _run(fn, ctx, draw, folder, ctx_key=None):
    """One draw; with a checkpoint folder a finished draw is loaded instead of recomputed, and a new one is
    written (atomically) as soon as it is done, so a crashed or killed run loses only the draws in flight."""
    if not folder:
        return fn(ctx, draw)
    # The name carries the whole context (data, schedule, options) and the whole draw (seed, window): two experiments,
    # two schedules or two datasets never share a checkpoint.
    key = ctx_key or digest_of(ctx)
    path = Path(folder) / f"{fn.__name__}-{key}-{digest_of(draw)}.pkl"
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:  # a truncated file from a killed writer: recompute
            path.unlink(missing_ok=True)
    result = fn(ctx, draw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result))
    os.replace(tmp, path)
    return result


def _call(job):
    fn, draw, folder, ctx_key = job
    return _run(fn, _CTX, draw, folder, ctx_key)


def map_draws(fn, ctx, draws, workers=1):
    draws = list(draws)
    folder = os.environ.get(CHECKPOINT_VARIABLE)
    ctx_key = digest_of(ctx) if folder else None
    if workers <= 1 or len(draws) <= 1:
        return [_run(fn, ctx, d, folder, ctx_key) for d in draws]
    first = []
    if os.environ.get("PI5RC_FIT_CACHE_DIR") and os.environ.get("PI5RC_FIT_CACHE_SEEDED") != "1":
        # The first draw runs alone so that the deterministic physics fits are computed once and cached; the
        # other draws then read them and only run their stochastic arms (odd/tasks/physics-once.md, S2).
        cache = Path(os.environ["PI5RC_FIT_CACHE_DIR"])
        # A saved first draw is used only when the cache it filled is still there; otherwise it is recomputed, so the
        # other draws never race to fill the cache with their own seeds.
        first_folder = folder if any(cache.glob("*.pkl")) else None
        first, draws = [_run(fn, ctx, draws[0], first_folder, ctx_key)], draws[1:]
    # The BLAS thread pools are sized when numpy is imported, which a worker does before any initializer
    # runs, so the limit has to be in the environment the workers are spawned with. Without it each of N
    # workers runs N threads and the run is barely faster than serial. The parent's own environment is
    # restored afterwards.
    saved = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    os.environ.update({k: "1" for k in THREAD_VARIABLES})
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(draws)), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init, initargs=(ctx,)) as pool:
            return first + list(pool.map(_call, [(fn, d, folder, ctx_key) for d in draws]))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
