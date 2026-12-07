"""Runner of the full experiment of protocol v09 on the MEASURED campaign.

Order: E0 first (its per-group gate conditions E1, E2 and E8), then E1, E2, E3, E4, E6, E7 and E8. Every
experiment runs its draws (seeds x repetitions) in `--workers` local processes through `draws_exec`; the
records are identical to a serial run. Records are written under ``<product>/Results/full`` with the
contrasts relabelled as in the protocol (E3.a, E4.pc, ...). The launch is the operator's: nothing here
runs at import time.

    python -m pi5rc_Benchmark.full --product pi5rc --workers 20 [--pilot] [--experiments e0 e1 ...]

Run it as a file or with ``-m``, never inside ``python -I -c``: worker processes are spawned and need an
importable main module.

Level C of protocol v17 (odd/tasks/campus-v17.md, S2-S4; gap list odd/tasks/campus-v17-audit.md): with the campus dataset
the runner passes the options of `LEVEL_C_OPTIONS` (the simple data-only MLP arm and the Holm family per regime in E1
and E2, the origin-held temperature sensitivity of E2, the v17 identifiability rule and E3.d reading and the full E3
report, the two dampings and the v17 verdict of E4, the unconditional Giacomini-White test of E7.a with both
reference arms, the identifiability rule of E3 in E8) and writes `blackbox-inputs.json`, the inputs of every black-box arm, before the first fit of E1 or
E2. The other datasets keep the calls they had.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from pi5rc.occupancy import load_calendar

from .experiment_e0 import gate_passed, run_e0
from .experiment_e3 import run_e3
from .experiment_e4 import V17_QUANTITIES, run_e4
from .experiment_e6 import run_e6
from .experiment_e7 import run_e7
from .experiment_e8 import run_e8
from .experiment_e9 import run_e9
from .experiment_e10 import run_e10
from .experiment_e11 import run_e11
from .experiment_e12 import run_e12
from .experiment_e13 import run_e13
from .experiment_e14 import run_e14
from .experiments import BASELINES, MLP_SIMPLE, REFERENCE_ARMS, blackbox_inputs, combine_h1, draw_seeds, run_forecast_experiment
from .poc import clean, write  # the same writers the proof of concept uses
from .seed_check import SeedSensitive, physics_seed_sensitivity

ORDER = ("e0", "e1", "e2", "e3", "e4", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13", "e14")  # v18 appends E9 to E11, v21 E12 and E13, v23 E14
LABELS = {
    "e3": {"H3a": "E3.a", "H3c": "E3.c", "H3d": "E3.d"},
    "e4": {"H4a": "E4.a", "H4b": "E4.b", "H4c": "E4.c", "PC4": "E4.pc"},
    "e6": {"H6a": "E6.a", "H6b": "E6.b"},
    "e7": {"H7a": "E7.a", "H7b": "E7.b", "H7c": "E7.c"},
}
RESULTS = "Results/full"
BLACKBOX_INPUTS_FILE = "blackbox-inputs.json"
MODES = {"e1": "one_step", "e2": "day_ahead"}
# Level C of protocol v17: the options the campus runner passes, per experiment; every default elsewhere is unchanged.
E1E2_BASELINES = (*BASELINES, MLP_SIMPLE)  # S3, v17 lines 291, 325, 352, 373
LEVEL_C_OPTIONS = {
    "e1": {"baselines": E1E2_BASELINES, "holm_family": "regime"},
    "e2": {"baselines": E1E2_BASELINES, "holm_family": "regime", "origin_held_sensitivity": True},
    "e3": {"identifiability_rule": "physical", "e3d_spanning_inconclusive": True, "extended_report": True},
    "e4": {"quantities": V17_QUANTITIES, "invalidation_not_supported": True},
    "e7": {"e7a_test": "giacomini-white", "reference_arms": REFERENCE_ARMS},  # S2, v17 lines 39, 296, 466; line 480
    "e8": {"identifiability_rule": "physical"},  # v17 line 494
}


def code_stamp():
    """Short digest of the source of both packages: a record or a checkpoint is reused only for the same code."""
    import hashlib

    root, digest = Path(__file__).resolve().parents[1], hashlib.sha1()
    for folder in ("pi5rc", "pi5rc_Benchmark"):
        for path in sorted((root / folder).glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def relabel(name, record):
    """Rename the local contrast keys of one experiment to the protocol's `E<n>.<x>` labels; values stay."""
    mapping = LABELS.get(name)
    if not mapping:
        return record

    def walk(value):
        if isinstance(value, dict):
            return {mapping.get(k, k): walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        return value

    return walk(record)


def _finished(product, name, common, results, dataset=None):
    """The written record of `name` when it was produced at exactly this scale, else None."""
    import json

    path = Path(product) / results / f"{name}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    expected = {"e4": 4, "e8": 1, "e9": 1, "e11": 1}.get(name, len(common["seeds"]) * common["repetitions"])  # E4: four training windows, E8: one evaluation
    draws = record.get("draws")  # a number, or the list of draws a driver's own record carries under that key
    record["draws"] = len(draws) if isinstance(draws, list) else draws
    import json as _json

    if record.get("scale") not in (None, _json.loads(_json.dumps(common))) or record.get("dataset") not in (None, dataset):
        return None  # another scale or another dataset (an unstamped legacy record is accepted)
    if record.get("code_stamp") not in (None, code_stamp()):  # a record from other code is never reused (an unstamped legacy one is)
        return None
    return record if record["draws"] == expected else None


def run_full(product, campaign, calendar, scale, *, experiments=ORDER, workers=1, fit_kwargs=None, on_start=None, resume=False, results=RESULTS, allow_seed_sensitive=False, dataset="campus", per_draw_fits=False, datasets_root=None):
    """Run the experiments in protocol order and write each record; returns the timing per experiment. With the campus
    dataset each experiment also receives its `LEVEL_C_OPTIONS` (protocol v17, level C)."""
    product = Path(product)
    level_c = LEVEL_C_OPTIONS if dataset == "campus" else {}
    common = {"seeds": tuple(scale["seeds"]), "repetitions": int(scale["repetitions"]), "bootstrap_repetitions": int(scale["bootstrap_repetitions"])}
    extra = {"fit_kwargs": fit_kwargs} if fit_kwargs else {}
    names = [n for n in ORDER if n in experiments]
    needs_root = ("e9", "e10", "e11", "e12", "e13", "e14")
    if datasets_root is None and any(n in names for n in needs_root):
        import warnings

        warnings.warn("E9 to E14 need the datasets root (levels T, P and C of protocols v18, v21 and v23); they are skipped in this run", stacklevel=2)
        names = [n for n in names if n not in needs_root]
    if "e0" not in names and any(n in names for n in ("e1", "e2", "e8")):
        import warnings

        warnings.warn("E1, E2 and E8 are read conditional on the gate G0 of E0, which is not part of this run: the gate is None and E8 is inconclusive", stacklevel=2)
    stamp = code_stamp()
    os.environ["PI5RC_FIT_CACHE_DIR"] = str(product / results / "fitcache" / stamp)  # shared by every experiment of this code
    gate, timing, h1_one_step = None, {}, None
    e10_record = None
    listed = {}
    for name in names:
        if name in MODES and name in level_c and not listed:  # v17 E1: the inputs of every black-box arm, before the first fit
            listed = {mode: blackbox_inputs(level_c[n]["baselines"], mode) for n, mode in MODES.items() if n in level_c}
            write(product / results / BLACKBOX_INPUTS_FILE, listed)
        done = _finished(product, name, common, results, dataset) if resume and name != "e0" else None
        if done is not None:  # E0 always runs again: it is cheap and the gate has to be in this process
            timing[name] = {"seconds": done["seconds"], "draws": done["draws"]}
            if name == "e1":
                h1_one_step = done.get("h1")
            continue
        if on_start:
            on_start(name)
        started = time.perf_counter()
        os.environ["PI5RC_CHECKPOINT_DIR"] = str(product / results / "checkpoints" / stamp / name)
        if name == "e0":
            record = run_e0(campaign)
            gate = {g: gate_passed(record, g) for g in ("S", "L")}
            cache_dir = os.environ.pop("PI5RC_FIT_CACHE_DIR", None)  # the check fits with the plain, uncached fit
            try:
                sensitivity = physics_seed_sensitivity(campaign, calendar, seeds=common["seeds"], repetitions=common["repetitions"], workers=workers, **extra)
            finally:
                if cache_dir is not None:
                    os.environ["PI5RC_FIT_CACHE_DIR"] = cache_dir
            record = {"groups": record, "gate": gate, "physics_seed_sensitivity": sensitivity}
        elif name in ("e1", "e2"):
            record = run_forecast_experiment(campaign, calendar, MODES[name], workers=workers, gate=gate, **common, **extra, **level_c.get(name, {}))
            if listed:
                record = {**record, "blackbox_inputs": listed[MODES[name]]}
        elif name == "e8":
            record = run_e8(campaign, calendar, workers=workers, gate=gate, **common, **extra, **level_c.get(name, {}))
        elif name == "e9":  # v18: the reading rule (H6), levels T, P and C; deterministic, one evaluation
            record = run_e9(datasets_root, workers=workers)
        elif name == "e10":  # v18: the assimilated forecast against the black boxes (H7a, H7b), the declared draws
            record = run_e10(datasets_root, workers=workers, draws=draw_seeds(tuple(common["seeds"]), common["repetitions"]))
            e10_record = record
        elif name == "e11":  # v18: the additive explanation (H8, exploratory), read from the E10 record
            import json

            source = e10_record if e10_record is not None else json.loads((product / results / "e10.json").read_text(encoding="utf-8"))
            record = run_e11(source)
        elif name == "e12":  # v21: the assimilated forecast against the Kalman grey-box (H9); deterministic, one evaluation
            record = run_e12(datasets_root, workers=workers)
        elif name == "e13":  # v21: the boundary on the public houses and the energy signature (H10, exploratory), the declared draws
            record = run_e13(datasets_root, workers=workers, draws=draw_seeds(tuple(common["seeds"]), common["repetitions"]))
        elif name == "e14":  # v23: the PSAO against stronger comparators (H11); E14.c runs the declared draws
            record = run_e14(datasets_root, workers=workers, draws=draw_seeds(tuple(common["seeds"]), common["repetitions"]))
        else:
            record = {"e3": run_e3, "e4": run_e4, "e6": run_e6, "e7": run_e7}[name](campaign, calendar, workers=workers, **common, **extra, **level_c.get(name, {}))
        if name == "e1":
            h1_one_step = record["h1"]
        if name == "e2" and h1_one_step is not None:
            record = {**record, "h1_combined": combine_h1(h1_one_step, record["h1"])}
        if name == "e0" and per_draw_fits and record["physics_seed_sensitivity"]["above_1_percent"]:
            record["physics_seed_sensitivity"]["fit_sharing"] = "per draw (the seed is part of the cache key)"
        seconds = time.perf_counter() - started
        draws = 1 if name in ("e0", "e8", "e9", "e11", "e12") else (4 if name == "e4" else len(common["seeds"]) * common["repetitions"])
        write(product / results / f"{name}.json", {"experiment": name, "seconds": seconds, "draws": draws, "workers": workers, "code_stamp": stamp, "dataset": dataset, "scale": common, **clean(relabel(name, record))})
        timing[name] = {"seconds": seconds, "draws": draws}
        if name == "e0" and record["physics_seed_sensitivity"]["above_1_percent"] and per_draw_fits:
            # protocol v10: a spread above 1 per cent withdraws the sharing of the fits between draws; fits are shared
            # between experiments of the same draw only (the seed is part of the cache key)
            os.environ["PI5RC_FIT_CACHE_SEEDED"] = "1"
        elif name == "e0" and record["physics_seed_sensitivity"]["above_1_percent"] and not allow_seed_sensitive:
            raise SeedSensitive("the physics fit depends on the seed (spread above 1 per cent, see e0.json): the sharing of the fits between draws is withdrawn by protocol v10; "
                                "decide with the operator, or rerun with --allow-seed-sensitive to continue anyway")
    os.environ.pop("PI5RC_CHECKPOINT_DIR", None)
    os.environ.pop("PI5RC_FIT_CACHE_DIR", None)
    os.environ.pop("PI5RC_FIT_CACHE_SEEDED", None)
    write(product / results / "run-scale.json", {**{k: list(v) if k == "seeds" else v for k, v in common.items()}, "workers": workers, "experiments": timing})
    return timing


def main(argv=None):
    from .data_loader import load_campaign
    from .poc import CALENDAR, configuration, datasets_root, scale

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product", default="pi5rc")
    parser.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--pilot", action="store_true", help="use the pilot scale of poc-config.json instead of the declared one")
    parser.add_argument("--dataset", choices=("campus", "cu-bems"), default="campus", help="the measured campus campaign (default) or the public CU-BEMS building")
    parser.add_argument("--per-draw-fits", action="store_true", help="when E0 finds the physics fit seed-dependent (above 1 per cent), continue with the fits made per draw, as protocol v10 prescribes")
    parser.add_argument("--allow-seed-sensitive", action="store_true", help="continue even when the seed-sensitivity check of E0 is above 1 per cent")
    parser.add_argument("--repetitions", type=int, help="override the repetitions of the scale (timing probes: a few draws run in single-thread workers)")
    parser.add_argument("--results", help="results folder under the product (default Results/full, or Results/full-cu-bems)")
    parser.add_argument("--resume", action="store_true", help="skip experiments already recorded at this scale (E0 always reruns)")
    parser.add_argument("--experiments", nargs="+", default=list(ORDER), choices=ORDER)
    args = parser.parse_args(argv)
    root = datasets_root(args.product)
    if args.dataset == "cu-bems":
        from .data_cu_bems import CALENDAR as CU_CALENDAR, load_cu_bems

        campaign, calendar_path, results = load_cu_bems(root), root / CU_CALENDAR, "Results/full-cu-bems"
    else:
        campaign, calendar_path, results = load_campaign(root), root / CALENDAR, RESULTS
    chosen = scale(configuration(args.product), args.pilot)
    if args.repetitions:
        chosen = {**chosen, "repetitions": args.repetitions}
    timing = run_full(args.product, campaign, load_calendar(calendar_path), chosen,
                      experiments=tuple(args.experiments), workers=args.workers, resume=args.resume, results=args.results or results, allow_seed_sensitive=args.allow_seed_sensitive, dataset=args.dataset, per_draw_fits=args.per_draw_fits,
                      datasets_root=root)
    for name, t in timing.items():
        print(f"{name}: {t['seconds']:.1f} s for {t['draws']} draw(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
