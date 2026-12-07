"""The public-level runner (protocol v17 levels P1 Annex 71 and P2 NZERTF, odd/tasks/public-level.md S29 and S35).

For one case (Annex 71 N2 and O5, NZERTF Y1 and Y2) it runs, in the order of the config, E1 and E2 (persistence, LightGBM, DLinear,
the simple MLP and the physics arm), E7 (the frozen physics plus the bounded corrector, the network without physics) and, for
Annex 71 only, the effective-conductance identification, and writes one JSON record per experiment under
``<product>/Results/public/<dataset>/<case>/``: ``e1.json``, ``e2.json``, ``e7.json``, ``identification.json`` and ``run-scale.json``
(the scale used, the mode 'pilot' or 'declared', and the seconds and draws of each experiment). The records keep what the experiments
return, without the draws of every arm (`poc.clean`): origin counts, usable hours and origin records per block, ``descriptive_only``,
``by_mode`` for NZERTF, the parameter counts, the scores, the significance rows and the verdicts. Nothing is written outside
``Results/public``.

The scale is ``<product>/public-config.json``: ``active`` is 'pilot' (one seed, one repetition, the real fit settings, the timing
probe), so a call without arguments never starts the declared scale (four seeds, five repetitions); only `pilot=False` or the
command-line flag ``--declared`` does. Everything handed to a worker of the spawn pool is a module-level function of the experiment
modules or plain data: the workers receive the campaign and the options, never a closure.

Remote contract (S36). The data root is the mounted directory of ``FORGE_INPUT_DATASETS`` when it holds the dataset folder, else the
config path; a missing folder for a requested case is an error (non-zero exit, nothing written), never a skip. One remote unit is one
case, named ``<dataset>/<case>`` (``annex71/N2``): ``FORGE_RUN_UNITS`` (a JSON list) selects the cases to run, ``FORGE_SESSION_DEADLINE`` stops
the run before an experiment that may not finish, with ``partial.json`` listing the units not finished in the working directory, and
``pi5rc.remote_stamp.write_shard`` leaves ``shard.json`` under the runner. An experiment whose record already carries the run's scale
(mode, seeds, repetitions, bootstrap repetitions, commit) and is in the stamp is not run again, so a continuation session resumes where
the first stopped; the draws are checkpointed in ``PI5RC_CHECKPOINT_DIR`` (under ``Results/public``) and every record is written atomically.

    python -m pi5rc_Benchmark.public_run --dataset annex71 --case N2 [--declared] [--workers N] [--experiments e1,e2]
"""



from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

from pi5rc import remote_stamp

from .data_public import DATASETS, load_public_case
from .draws_exec import CHECKPOINT_VARIABLE
from .experiment_e7 import run_e7
from .experiments import run_forecast_experiment
from .poc import clean, read
from .public_campaign import to_campaign
from .public_identification import HTC_W_PER_K, identify_case

CONFIG = "public-config.json"
RESULTS = Path("Results") / "public"
EXPERIMENTS = ("e1", "e2", "e7", "identification")
SCALE_KEYS = ("seeds", "repetitions", "bootstrap_repetitions", "fit_kwargs", "dlinear_params", "mlp_params", "corrector_kwargs")
INPUT_DATASETS = "FORGE_INPUT_DATASETS"
RUN_UNITS = "FORGE_RUN_UNITS"
SESSION_DEADLINE = "FORGE_SESSION_DEADLINE"
CHECKPOINTS = ".checkpoints"
LIBRARIES = ("numpy", "scipy", "torch", "lightgbm", "matplotlib", "threadpoolctl")


def configuration(product):
    return read(Path(product) / CONFIG)


def scale(config, pilot):
    """The seeds, repetitions and bootstrap repetitions of the scale (and the optional settings of a smoke, absent from the committed config)."""
    s = config["pilot"] if pilot else config["declared"]
    out = {"seeds": [int(x) for x in s["seeds"]], "repetitions": int(s["repetitions"]), "bootstrap_repetitions": int(s["bootstrap_repetitions"])}
    for key in ("fit_kwargs", "dlinear_params", "mlp_params", "corrector_kwargs"):
        if s.get(key):
            out[key] = dict(s[key])
    if "mu_grid" in out.get("fit_kwargs", {}):
        out["fit_kwargs"]["mu_grid"] = tuple(out["fit_kwargs"]["mu_grid"])
    return out


def experiments_of(config, dataset):
    return tuple(config["experiments"][dataset])


def unit_id(dataset, case):
    """The remote unit of one case: ``annex71/N2``."""
    return f"{dataset}/{case}"


def code_commit():
    """The commit of the code that runs (`remote_stamp.commit`: git, else the pin the remote runner exports), or None."""
    return remote_stamp.commit()


def environment():
    """The Python and library versions of the run (a library that is not installed is None)."""
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "libraries": versions}


def datasets_root(product, config):
    """The datasets folder of the config, relative to the product folder (an absolute path stays as it is)."""
    return (Path(product) / config["datasets_root"]).resolve()


def _mounted():
    """The directories ``FORGE_INPUT_DATASETS`` maps its refs to (a JSON object ref -> directory or null; a plain path is read as one directory)."""
    raw = os.environ.get(INPUT_DATASETS)
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    values = [value] if isinstance(value, str) else list(value.values()) if isinstance(value, dict) else []
    return [Path(v) for v in values if isinstance(v, str) and v]


def _holder(root, folder):
    """The directory that holds `folder`: `root` itself or, at most three levels below it, the first directory that does (the sub-path
    below the mount is the service's and is never hard-coded)."""
    if (root / folder).is_dir():
        return root
    for depth in (1, 2, 3):
        for hit in sorted(root.glob("/".join(["*"] * depth) + "/" + folder)):
            if hit.is_dir():
                return hit.parent
    return None


def data_root(product, config, dataset):
    """The datasets folder that holds the dataset's folder: a directory mounted through ``FORGE_INPUT_DATASETS`` when one has it, else
    the config path. Raises FileNotFoundError when neither has it: a requested case never runs, and never skips, without its data."""
    folder = DATASETS[dataset]
    for mount in _mounted():
        holder = _holder(mount, folder)
        if holder is not None:
            return holder
    configured = datasets_root(product, config)
    if (configured / folder).is_dir():
        return configured
    mounts = [str(m) for m in _mounted()]
    raise FileNotFoundError(f"the dataset folder {folder} ({dataset}) is not in the mounted inputs {mounts or INPUT_DATASETS + ' unset'} "
                            f"nor under the configured datasets root {configured}")


def _check(config, dataset, case, names):
    if dataset not in config["cases"] or case not in config["cases"][dataset]:
        raise ValueError(f"{dataset} {case} is not a case of the public config ({config['cases']})")
    for name in names:
        if name not in EXPERIMENTS:
            raise ValueError(f"Unknown public experiment {name!r}; the choices are {EXPERIMENTS}")
        if name == "identification" and dataset != "annex71":
            raise ValueError("The identification runs at Annex 71 only: at NZERTF the COP is not identifiable from electrical power alone (S20(b), S27)")


def _write(base, name, value):
    """Write under `base` (Results/public/<dataset>/<case>) and nowhere else, atomically: a temporary file beside the target, then a rename,
    so a killed run leaves the old record or none, never half of one."""
    path = (Path(base) / name).resolve()
    if Path(base).resolve() not in path.parents:
        raise ValueError(f"Refusing to write outside {base}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _run_one(name, campaign, extras, common, workers, config, case):
    """The record of one experiment and its draws."""
    fit = {"fit_kwargs": common["fit_kwargs"]} if "fit_kwargs" in common else {}
    seeds, repetitions, boot = common["seeds"], common["repetitions"], common["bootstrap_repetitions"]
    draws = len(seeds) * repetitions
    if name in ("e1", "e2"):
        extra = {k: common[k] for k in ("dlinear_params", "mlp_params") if k in common}
        record = run_forecast_experiment(campaign, None, "one_step" if name == "e1" else "day_ahead", baselines=tuple(config["baselines"]),
                                         public=extras, seeds=seeds, repetitions=repetitions, bootstrap_repetitions=boot, workers=workers,
                                         **fit, **extra)
    elif name == "e7":
        extra = {"corrector_kwargs": common["corrector_kwargs"]} if "corrector_kwargs" in common else {}
        record = run_e7(campaign, None, public=extras, baselines=tuple(config.get("e7_baselines", ())), seeds=seeds, repetitions=repetitions,
                        bootstrap_repetitions=boot, workers=workers, **fit, **extra)
    else:
        kwargs = dict(common.get("fit_kwargs", {}))
        grid = {"mu_grid": kwargs.pop("mu_grid")} if "mu_grid" in kwargs else {}
        record = identify_case(campaign, extras, case_name=case, reference_w_per_k=HTC_W_PER_K[case], repetitions=boot, workers=workers,
                               fit_kwargs=kwargs or None, **grid)
        draws = boot
    return record, draws


def _deadline():
    raw = os.environ.get(SESSION_DEADLINE)
    return float(raw) if raw else None


def _done(base, name, scale_record, common_clean, mode):
    """The timing of `name` when its record already carries this run's scale and the stamp lists it at the same scale, else None."""
    try:
        record, old = read(Path(base) / f"{name}.json"), read(Path(base) / "run-scale.json")
    except (OSError, ValueError):
        return None
    if record.get("scale") != scale_record or old.get("mode") != mode or any(old.get(k) != common_clean.get(k) for k in SCALE_KEYS):
        return None
    return old.get("experiments", {}).get(name)


@contextlib.contextmanager
def _checkpoint_folder(base, commit):
    """Sets ``PI5RC_CHECKPOINT_DIR`` for the draws of the case (a folder per commit under the case's records) unless the caller set one;
    yields the folder this call made the checkpoint folder, or None."""
    if os.environ.get(CHECKPOINT_VARIABLE):
        yield None
        return
    folder = Path(base) / CHECKPOINTS / (commit or "no-commit")[:12]
    os.environ[CHECKPOINT_VARIABLE] = str(folder)
    try:
        yield folder
    finally:
        os.environ.pop(CHECKPOINT_VARIABLE, None)


def run_public_case(product, dataset, case, *, pilot=None, workers=1, experiments=None, loader=None):
    """Run the experiments of the config for one case and write its records and its run-scale stamp.

    `pilot=None` reads the active scale of the config ('pilot'); `experiments=None` runs the config's list for the dataset. Returns
    {experiment: {"seconds", "draws"}} for the experiments of the case that are done: run now, or skipped because their record already
    carries this scale (an experiment not yet done, for the session deadline, is not in it). A dataset folder that is not there raises
    FileNotFoundError and nothing is written. `loader` (default `data_public.load_public_case`) replaces the case reader, for a case that
    is not in the datasets folder."""
    config = configuration(product)
    names = tuple(experiments or experiments_of(config, dataset))
    _check(config, dataset, case, names)
    if loader is None:
        root = data_root(product, config, dataset)
        loader = load_public_case
    else:
        root = datasets_root(product, config)
    pilot = config.get("active", "pilot") == "pilot" if pilot is None else pilot
    mode = "pilot" if pilot else "declared"
    common = scale(config, pilot)
    common_clean = clean(common)
    commit = code_commit()
    scale_record = {"mode": mode, "seeds": list(common["seeds"]), "repetitions": common["repetitions"],
                    "bootstrap_repetitions": common["bootstrap_repetitions"], "commit": commit}
    base = Path(product) / RESULTS / dataset / case
    try:
        old = read(base / "run-scale.json")
    except (OSError, ValueError):
        old = {}
    same = old.get("mode") == mode and all(old.get(k) == common_clean.get(k) for k in SCALE_KEYS)  # another scale replaces the stamp
    earlier = dict(old.get("experiments", {})) if same else {}
    timing, loaded = {}, None
    with _checkpoint_folder(base, commit) as checkpoints:
        for name in names:
            finished = _done(base, name, scale_record, common_clean, mode)
            if finished is not None:
                timing[name] = finished
                continue
            deadline = _deadline()  # read before each experiment, as the contract says
            if deadline is not None and time.time() + float(earlier.get(name, {}).get("seconds", 0.0)) > deadline:
                break  # the next experiment may not finish in this session: what is written resumes in the next one
            if loaded is None:
                loaded = to_campaign(loader(root, dataset, case))
            started = time.perf_counter()
            record, draws = _run_one(name, loaded[0], loaded[1], common, workers, config, case)
            seconds = time.perf_counter() - started
            body = clean(record)
            if isinstance(body.get("draws"), list):  # the experiment's own list of (seed, repetition) draws; `draws` is the count
                body["draw_seeds"] = body.pop("draws")
            _write(base, f"{name}.json", {**body, "experiment": name, "dataset": dataset, "case": case, "seconds": seconds, "draws": draws,
                                          "scale": scale_record})
            timing[name] = {"seconds": seconds, "draws": draws}
            stamp = {**common_clean, "mode": mode, "dataset": dataset, "case": case, "workers": workers, "protocol": config.get("protocol"),
                     "commit": commit, **environment(), "experiments": {**earlier, **timing}}
            _write(base, "run-scale.json", stamp)
        if checkpoints is not None and all(n in timing for n in names):
            shutil.rmtree(base / CHECKPOINTS, ignore_errors=True)  # the case is complete: its draws are in the records
    return timing


def _units():
    """The units ``FORGE_RUN_UNITS`` selects (a JSON list of strings), or None when the variable is not set."""
    raw = os.environ.get(RUN_UNITS)
    if raw is None:
        return None
    value = json.loads(raw)
    if not isinstance(value, list) or not all(isinstance(u, str) for u in value):
        raise ValueError(f"{RUN_UNITS} must be a JSON list of unit ids such as [\"annex71/N2\"], not {raw!r}")
    return value


def run_public(product="pi5rc", *, pilot=None, workers=1, experiments=None, dataset=None, loader=None, units=None):
    """`run_public_case` for every case of the config (or of one `dataset`): {"<dataset>/<case>": timing}.

    `units` (default ``FORGE_RUN_UNITS``) restricts the run to those ``<dataset>/<case>`` ids, an id that is not a case of the config is a
    ValueError. Before any case runs, every requested dataset folder must be there (FileNotFoundError, nothing written)."""
    config = configuration(product)
    units = _units() if units is None else list(units)
    every = [(ds, case) for ds, cases in config["cases"].items() for case in cases]
    if units is not None:
        unknown = [u for u in units if u not in {unit_id(*c) for c in every}]
        if unknown:
            raise ValueError(f"Unknown unit {', '.join(unknown)}; the cases of the public config are {[unit_id(*c) for c in every]}")
    cases = [(ds, case) for ds, case in every if dataset in (None, ds) and (units is None or unit_id(ds, case) in units)]
    if loader is None:
        for ds in dict.fromkeys(ds for ds, _ in cases):
            data_root(product, config, ds)
    extra = {} if loader is None else {"loader": loader}
    out = {}
    for ds, case in cases:
        if experiments is not None and ds != "annex71" and "identification" in experiments:
            names = tuple(e for e in experiments if e != "identification")
        else:
            names = experiments
        out[unit_id(ds, case)] = run_public_case(product, ds, case, pilot=pilot, workers=workers, experiments=names, **extra)
    return out


def _remaining(config, result, experiments):
    """The units of `result` with an experiment not done."""
    out = []
    for key, timing in result.items():
        ds = key.split("/")[0]
        names = [e for e in (experiments or experiments_of(config, ds)) if not (e == "identification" and ds != "annex71")]
        if any(n not in timing for n in names):
            out.append(key)
    return out


def main(argv=None, *, loader=None):
    parser = argparse.ArgumentParser(prog="python -m pi5rc_Benchmark.public_run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--product", default="pi5rc", help="the product folder that holds public-config.json (default pi5rc)")
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="annex71 or nzertf; without --case every case of the dataset runs")
    parser.add_argument("--case", help="N2, O5, Y1 or Y2; without --dataset and --case every case of the config runs (or FORGE_RUN_UNITS)")
    parser.add_argument("--declared", action="store_true", help="run the declared scale (four seeds, five repetitions); without it the active scale of the config, the pilot")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--experiments", help="comma-separated subset of e1,e2,e7,identification")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    names = tuple(x.strip() for x in args.experiments.split(",") if x.strip()) if args.experiments else None
    options = {"pilot": False if args.declared else None, "workers": args.workers, "experiments": names}
    if loader is not None:
        options["loader"] = loader
    if args.case and not args.dataset:
        parser.error("--case needs --dataset")
    try:
        if args.case:
            result = {unit_id(args.dataset, args.case): run_public_case(args.product, args.dataset, args.case, **options)}
        else:
            result = run_public(args.product, dataset=args.dataset, **options)
    except FileNotFoundError as exc:  # a missing data folder is a failure, never a skip
        sys.exit(f"public_run: {exc}")
    for key, timing in result.items():
        print(key, {k: round(v["seconds"], 1) for k, v in timing.items()})
    config = configuration(args.product)
    remaining = _remaining(config, result, names)
    if remaining and os.environ.get(SESSION_DEADLINE):  # the session deadline stopped the run: the contract's marker, exit 0
        Path("partial.json").write_text(json.dumps({"remaining": remaining}), encoding="utf-8")
    mode = "declared" if args.declared else ("pilot" if config.get("active", "pilot") == "pilot" else "declared")
    common = scale(config, mode == "pilot")
    summary = {"units": result, "remaining": remaining, "protocol": config.get("protocol"), "commit": code_commit(),
               "scale": {"mode": mode, "seeds": common["seeds"], "repetitions": common["repetitions"], "bootstrap_repetitions": common["bootstrap_repetitions"]}}
    summary["environment"] = environment()  # `runs.environment.python`, the evidence a smoke declares
    remote_stamp.write_shard(summary)  # writes shard.json under the runner (FORGE_RUN_MODE) only
    return result


if __name__ == "__main__":
    main()
