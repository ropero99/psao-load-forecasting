"""Kaggle environment probe and tiny timing test. Synthetic data only.

Reads no dataset and no campus file: the outdoor series, the occupancy and the energy are generated here.
Writes `env_probe.json` into the working directory and returns the same record, which `remote_stamp.stamped`
stores under `runs` of `shard.json`.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

N_HOURS = 2000
TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
AUX = 0.2
MAX_NFEV = 60
MU_GRID = (1e-5, 1e-4, 1e-3, 1e-2)
BUDGET_SECONDS = 600.0  # stop adding parallel rounds once this much wall time was used


def _versions():
    """Library versions through literal imports; a missing library is reported, never raised."""
    found = {}
    for name in ("numpy", "scipy", "torch", "lightgbm"):
        try:
            if name == "numpy":
                import numpy as module
            elif name == "scipy":
                import scipy as module
            elif name == "torch":
                import torch as module
            else:
                import lightgbm as module
            found[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
            found[name] = f"unavailable: {type(exc).__name__}"
    return found


def _ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _cgroup_memory():
    try:
        return Path("/sys/fs/cgroup/memory.max").read_text().strip()
    except OSError:
        pass
    try:
        return Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text().strip()
    except OSError:
        return None


def environment():
    record = {
        "python": sys.version,
        "platform": platform.platform(),
        "versions": _versions(),
        "cpu_count": os.cpu_count(),
        "sched_getaffinity": len(os.sched_getaffinity(0)),
        "ram_bytes": _ram_bytes(),
        "cgroup_memory_max": _cgroup_memory(),
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        run = subprocess.run([smi, "-L"], capture_output=True, text=True, check=False)
        record["nvidia_smi_L"] = run.stdout.strip().splitlines() if run.returncode == 0 else f"exit {run.returncode}"
    else:
        record["nvidia_smi_L"] = None
    try:
        import torch

        count = torch.cuda.device_count()
        record["torch"] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": count,
            "devices": [torch.cuda.get_device_name(i) for i in range(count)],
            "cuda_version": torch.version.cuda,
        }
    except Exception as exc:  # noqa: BLE001
        record["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    return record


def world(seed=3):
    """Synthetic outdoor temperature (sinusoid plus noise), occupancy and the energy of one simulated group."""
    import numpy as np

    from pi5rc.forecast import make_parameters
    from pi5rc.simulate import simulate

    rng = np.random.default_rng(seed)
    t = np.arange(N_HOURS)
    outdoor = 28 + 4 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / (24 * 7)) + rng.normal(0, 0.3, N_HOURS)
    occ = (((t % 24) >= 6) & ((t % 24) < 18) & ((t // 24) % 7 < 5)).astype(int)
    started = time.perf_counter()
    sim = simulate(
        make_parameters(TRUE), outdoor, occ.astype(float), occ.astype(bool), initial_mass=26.0, air_fraction=0.5,
        occupied=24.0, setback=24.0, capacity=1e6, cop_map=lambda te, plr: 3.0, auxiliary=AUX,
        dt=1.0, seed=11, noise_std=0.05,
    )
    return outdoor, occ, np.maximum(sim.energy, 0.0), time.perf_counter() - started


def one_fit(seed):
    """One `fit_group` on the synthetic group; returns its own wall seconds."""
    from pi5rc.fit_real import fit_group

    outdoor, occ, energy, _ = world()
    blocks = {"train": slice(0, 1400), "validation": slice(1400, 1700)}
    started = time.perf_counter()
    result = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=seed, mu_grid=MU_GRID, max_nfev=MAX_NFEV)
    return {"seconds": time.perf_counter() - started, "pid": os.getpid(), "selected_mu": result.get("selected_mu")}


def parallel_round(workers):
    """`workers` fits at once in `workers` spawned processes: the wall time of the whole round."""
    # A spawned child starts a fresh interpreter: hand it the `src` this module was imported from.
    src = str(Path(__file__).resolve().parents[1])
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
    context = mp.get_context("spawn")
    # The runner's `__main__` is a script with no main guard: a spawned child that re-imported it would run the
    # whole job again and die. Without `__file__` and `__spec__` on `__main__` the child imports only this module.
    main = sys.modules["__main__"]
    saved = {"__file__": main.__dict__.pop("__file__", None), "__spec__": main.__dict__.get("__spec__")}
    main.__dict__["__spec__"] = None
    try:
        started = time.perf_counter()
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            results = list(pool.map(one_fit, range(100, 100 + workers)))
        wall = time.perf_counter() - started
    finally:
        main.__dict__["__spec__"] = saved["__spec__"]
        if saved["__file__"] is not None:
            main.__dict__["__file__"] = saved["__file__"]
    return {"workers": workers, "tasks": workers, "wall_seconds": wall,
            "per_fit_seconds": [r["seconds"] for r in results]}


def timing():
    out = {"n_hours": N_HOURS, "max_nfev": MAX_NFEV, "mu_grid": list(MU_GRID)}
    _, _, _, out["simulate_seconds"] = world()
    out["single_fit"] = one_fit(42)  # in-process, includes the first-call import cost
    out["single_fit_warm"] = one_fit(43)
    available = len(os.sched_getaffinity(0))
    rounds, spent = [], 0.0
    for workers in sorted({1, 2, available}):
        if spent > BUDGET_SECONDS:
            rounds.append({"workers": workers, "skipped": "time budget"})
            continue
        row = parallel_round(workers)
        spent += row["wall_seconds"]
        rounds.append(row)
    base = next((r["wall_seconds"] for r in rounds if r.get("workers") == 1 and "wall_seconds" in r), None)
    for row in rounds:
        if base and "wall_seconds" in row:
            # weak scaling: N fits in N processes; ideal wall time equals the 1-process round
            row["efficiency_vs_1"] = base / row["wall_seconds"]
            row["throughput_fits_per_s"] = row["tasks"] / row["wall_seconds"]
    out["parallel"] = rounds
    return out


def smoke(**_kwargs):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    started = time.perf_counter()
    record = {"environment": environment()}
    record["timing"] = timing()
    record["total_seconds"] = time.perf_counter() - started
    Path("env_probe.json").write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True, default=str))
    return record


from pi5rc.remote_stamp import stamped  # noqa: E402

smoke = stamped(smoke)
