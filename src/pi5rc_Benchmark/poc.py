"""Proof of concept of protocol v08 on the model-generated toy campaign: the declared flow.

Five steps, each reading what the one before wrote under ``<product>/Results``:
``generate`` -> ``run_arms`` -> ``metrics`` -> ``significance`` -> ``report``.
The scale is the one configuration in ``<product>/poc-config.json``; the pilot is that configuration with
the repetition count lowered, never a different program. No measured consumption is read: the toy keeps the
real hourly axis, outdoor temperature and calendar, and simulates the energy (see ``toy_world``).
"""

from __future__ import annotations

import json
import os
import time
from functools import partial
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pi5rc.occupancy import load_calendar

from . import toy_gate
from .experiment_e0 import run_e0
from .experiment_e3 import run_e3
from .experiment_e4 import run_e4
from .experiment_e6 import run_e6
from .experiment_e7 import run_e7
from .experiment_e8 import LIMIT_E8C_T2, THRESHOLD_E8C, run_e8c
from .experiments import BASELINES, MLP_SIMPLE, run_forecast_experiment
from .toy_variants import frozen_physics_nrmse, mismatch_gap
from .toy_world import make_toy_campaign

EXPERIMENTS = ("e1", "e2", "e3", "e4", "e6", "e7")
TOY_GATE = "toy-gate"  # Results/toy-gate/<world>/<experiment>.json and Results/toy-gate/gate.json (protocol v11, level T)
CALENDAR = "ee-ia-consumo-circuitos/calendar-2024-2025.json"
RESULTS = "Results"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def configuration(product):
    return read(Path(product) / "poc-config.json")


def datasets_root(product):
    """The ``datasets`` directory of the workspace: the nearest ancestor that holds the campaign folder."""
    here = Path(product).resolve()
    for parent in [here, *here.parents]:
        if (parent / "datasets" / CALENDAR).exists():
            return parent / "datasets"
    raise FileNotFoundError("no datasets directory holding the calendar was found above the product folder")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if k != "draws_by_arm"}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size < 200 else {"shape": list(value.shape)}
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None  # NaN and infinity are not JSON: a missing number is written as null
    return value


def scale(config, pilot):
    s = config["pilot"] if pilot else config["declared"]
    return {
        "seeds": list(s["seeds"]),
        "repetitions": int(s["repetitions"]),
        "bootstrap_repetitions": int(s["bootstrap_repetitions"]),
    }


def generate(product="pi5rc"):
    """Write the known truth of the toy campaign; the series themselves are regenerated from the seed."""
    config = configuration(product)
    root = datasets_root(product)
    campaign, truth = make_toy_campaign(root, root / CALENDAR, seed=config["toy_seed"])
    write(
        Path(product) / RESULTS / "toy/world.json",
        {
            "toy_seed": config["toy_seed"],
            "hours": len(campaign.timestamps),
            "groups": sorted(truth["parameters"]),
            "true_parameters": {g: clean(np.asarray(v)) for g, v in truth["parameters"].items()},
            "auxiliary": clean(truth["auxiliary"]),
        },
    )


def run_arms(product="pi5rc", *, pilot=None, experiments=EXPERIMENTS, reuse=False, variant=None, workers=1, comparison=False):
    """Run the declared experiments on the toy campaign and record each one's own result and its seconds.

    `pilot=None` reads the active scale from the configuration (`"active": "pilot"` until the operator
    authorizes the declared scale), so a step run without arguments can never start the full campaign.

    `reuse=True` is for the step's notebook, which has to execute against these sources without paying for the
    campaign twice: when every record already written under `Results/poc` was produced at this very scale, it
    returns and recomputes nothing; any other state runs the campaign.

    `variant` (None by default) selects a toy world of the v11 toy gate (T0a, T0b, T1_no_temperature, T1_no_spectral,
    T1_no_residual, T2) and hands the run to `run_toy_world`: its scale and records are the toy gate's, under
    `Results/toy-gate`, and `experiments` then defaults to the world's own list (E0 and E8.c included). `comparison=True` runs
    instead the world's `toy_gate.comparison` list (the runs that complete the comparison table)."""
    if variant is not None:
        return run_toy_world(product, variant, pilot=pilot, experiments=None if experiments == EXPERIMENTS else experiments, workers=workers, comparison=comparison)
    config = configuration(product)
    pilot = config.get("active", "pilot") == "pilot" if pilot is None else pilot
    if reuse and _written_at_scale(product, scale(config, pilot), pilot, experiments):
        return
    root = datasets_root(product)
    campaign, _ = make_toy_campaign(root, root / CALENDAR, seed=config["toy_seed"])
    calendar = load_calendar(root / CALENDAR)
    common = scale(config, pilot)
    timing = {}
    for name in experiments:
        started = time.perf_counter()
        if name in ("e1", "e2"):
            record = run_forecast_experiment(campaign, calendar, "one_step" if name == "e1" else "day_ahead", **common)
        else:
            record = {"e3": run_e3, "e4": run_e4, "e6": run_e6, "e7": run_e7}[name](campaign, calendar, **common)
        seconds = time.perf_counter() - started
        draws = len(common["seeds"]) * common["repetitions"]
        write(Path(product) / RESULTS / f"poc/{name}.json", {"experiment": name, "seconds": seconds, "draws": draws, **clean(record)})
        timing[name] = {"seconds": seconds, "draws": draws}
    write(Path(product) / RESULTS / "poc/run-scale.json", {**common, "pilot": bool(pilot), "experiments": timing})
    write(Path(product) / RESULTS / "timing.json", timing_record(config, timing))


def toy_gate_configuration(product):
    config = configuration(product)
    if "toy_gate" not in config:
        raise KeyError("poc-config.json has no toy_gate entry")
    return config, config["toy_gate"]


def run_toy_world(product="pi5rc", variant="T0a", *, pilot=None, experiments=None, workers=1, comparison=False):
    """Run one world of the toy gate and write each experiment's record to `Results/toy-gate/<variant>/<name>.json`.

    The scale is `toy_gate.pilot` or `toy_gate.declared` of `poc-config.json` (`toy_gate.active`, "pilot" until the
    operator authorizes the declared 4 seeds x 5 repetitions, so a call without arguments never starts it); the
    experiments are `toy_gate.worlds[variant]` unless given. E1 and E2 carry the simple data-only MLP arm beside the
    physics arm and the other baselines; E3 and E6 apply the v11 thresholds of `toy_gate.thresholds`; E8.c runs on
    independent worlds of the same variant with the 15 % threshold (30 % for T2); `mismatch_gap` fits the frozen
    physics on the T2 world (moderate; T2_strong is a diagnostic only) and on its matched T0 world. The per-origin differentials the gate's tests need are
    stored under `gate_series` (before `clean` drops the draws).

    `comparison=True` (False by default: nothing changes) takes the experiments from `toy_gate.comparison[variant]` instead, the
    smallest set of runs that completes the comparison table on the same seeds and origins (E1 and E2 where the world lacks
    them, and `e7c`: E7 with the aggregate hybrid, the true-parameter arm and the tau readings of `comparison_arms`, on the
    toy world's own true parameters and the cap `thresholds.e3_aggregate_a_cap`). Its records are new files (`e1`, `e2`, `e7c`) and
    its run stamp is `run-scale-comparison.json`, so no record or stamp of the declared run is overwritten."""
    config, tg = toy_gate_configuration(product)
    pilot = tg.get("active", "pilot") == "pilot" if pilot is None else pilot
    common = scale({"pilot": tg["pilot"], "declared": tg["declared"]}, pilot)
    if comparison and "comparison" not in tg:
        raise KeyError("poc-config.json has no toy_gate.comparison entry")
    names = tuple(experiments or (tg["comparison"][variant] if comparison else tg["worlds"][variant]))
    thresholds, fit_kwargs, mlp_params = tg.get("thresholds", {}), tg.get("fit_kwargs") or None, tg.get("mlp_params") or {}
    root = datasets_root(product)
    calendar_path = root / CALENDAR
    campaign, truth = make_toy_campaign(root, calendar_path, seed=config["toy_seed"], variant=variant)
    calendar = load_calendar(calendar_path)
    fit = {"fit_kwargs": fit_kwargs} if fit_kwargs else {}
    draws = len(common["seeds"]) * common["repetitions"]
    timing = {}
    for name in names:
        started = time.perf_counter()
        if name == "e0":
            record = run_e0(campaign)
        elif name in ("e1", "e2"):
            record = run_forecast_experiment(campaign, calendar, "one_step" if name == "e1" else "day_ahead", baselines=(*BASELINES, MLP_SIMPLE),
                                             mlp_params=mlp_params, workers=workers, **fit, **common)
        elif name == "e3":
            record = run_e3(campaign, calendar, workers=workers, margin_pp=thresholds.get("e3_margin_pp"),
                            aggregate_a_cap=thresholds.get("e3_aggregate_a_cap"), **fit, **common)
        elif name == "e4":
            record = run_e4(campaign, calendar, workers=workers, **fit, **common)
        elif name == "e6":
            record = run_e6(campaign, calendar, workers=workers, margin_pp=thresholds.get("e6_margin_pp", 2.0),
                            min_band_fall=thresholds.get("e6_min_band_fall"), **fit, **common)
        elif name == "e7":
            record = run_e7(campaign, calendar, workers=workers, **fit, **common)
        elif name == "e7c":
            record = run_e7(campaign, calendar, workers=workers, baselines=(), comparison={"truth": truth.get("parameters"), "aggregate_a_cap": thresholds.get("e3_aggregate_a_cap")}, **fit, **common)
        elif name == "e8c":
            record = run_e8c(root, calendar_path, workers=workers, seeds=common["seeds"], repetitions=common["repetitions"], fit_kwargs=fit_kwargs,
                             threshold=LIMIT_E8C_T2 if variant in ("T2", "T2_strong") else THRESHOLD_E8C, bootstrap_repetitions=common["bootstrap_repetitions"],
                             make_world=partial(make_toy_campaign, variant=variant))  # picklable for the spawn pool; a lambda is not
        elif name == "mismatch_gap":
            keep = {k: v for k, v in (fit_kwargs or {}).items() if k in ("max_nfev", "mu_grid")}
            gap = mismatch_gap(root, calendar_path, seeds=(config["toy_seed"],), variant=variant if variant == "T2_strong" else "T2", nrmse_fn=lambda c, t, g, s: frozen_physics_nrmse(c, t, g, s, **keep))
            record = {**gap, "per_group_seed": {f"{g}|{s}": v for (g, s), v in gap["per_group_seed"].items()}}
        else:
            raise ValueError(f"Unknown toy-gate experiment {name!r}")
        seconds = time.perf_counter() - started
        series = toy_gate.collect_series(name, record, campaign)
        write(Path(product) / RESULTS / TOY_GATE / variant / f"{name}.json",
              {"experiment": name, "variant": variant, "seconds": seconds, "draws": draws, "gate_series": series, **clean(record)})
        timing[name] = {"seconds": seconds, "draws": draws}
    stamp = "run-scale-comparison.json" if comparison else "run-scale.json"
    write(Path(product) / RESULTS / TOY_GATE / variant / stamp, {**common, "pilot": bool(pilot), "variant": variant, "experiments": timing})
    return timing


def gate_toy(product="pi5rc"):
    """Apply the v11 thresholds to the records under `Results/toy-gate` and write `Results/toy-gate/gate.json`."""
    _, tg = toy_gate_configuration(product)
    return toy_gate.run_gate(Path(product) / RESULTS / TOY_GATE, tg.get("gate_thresholds"))


def ram_gb():
    """Installed memory in GB from /proc/meminfo, 0.0 where it cannot be read."""
    try:
        kib = int(next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal")).split()[1])
    except (OSError, StopIteration, ValueError):
        return 0.0
    return round(kib / 1024 / 1024, 1)


def _written_at_scale(product, common, pilot, experiments):
    """Whether `Results/poc` holds every experiment's record and a run stamp for exactly this scale."""
    base = Path(product) / RESULTS / "poc"
    stamp = base / "run-scale.json"
    if not stamp.exists() or not all((base / f"{name}.json").exists() for name in experiments):
        return False
    run = read(stamp)
    return {**{k: run.get(k) for k in common}, "pilot": run.get("pilot")} == {**common, "pilot": bool(pilot)} and set(run["experiments"]) == set(experiments)


def timing_record(config, timing):
    """`Results/timing.json` in the schema `remote-parallelism estimate` reads: the schema's only unit label is "epoch", read here as one draw (a seed x
    repetition) of one experiment, so the estimate over `poc` and `full` is the sum of the per-draw seconds
    times the number of draws the scale declares. Measured here on the CPU that ran it, never scaled."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    measurements = [
        {
            "measuredAt": now, "host": "local", "device": "cpu", "arm": name, "unit": "epoch",
            "secondsPerUnit": max(t["seconds"] / t["draws"], 0.0001), "unitsMeasured": t["draws"],
            "candidate": "local-cpu-1", "processes": 1,
        }
        for name, t in timing.items()
    ]
    declared, poc = scale(config, False), scale(config, True)
    return {
        "schema": 2,
        "hosts": {"local": {"cpuCount": os.cpu_count() or 1, "ramGB": ram_gb(), "mps": False, "cuda": False}},
        "measurements": measurements,
        "scales": {
            "poc": {"arms": len(timing), "folds": 1, "seeds": len(poc["seeds"]) * poc["repetitions"], "epochs": 1},
            "full": {"arms": len(timing), "folds": 1, "seeds": len(declared["seeds"]) * declared["repetitions"], "epochs": 1},
        },
    }


def _records(product):
    return {n: read(Path(product) / RESULTS / f"poc/{n}.json") for n in EXPERIMENTS if (Path(product) / RESULTS / f"poc/{n}.json").exists()}


TERMS = ("data", "physics", "prior", "spectral")


def term_totals(record):
    """Mean over the draws of each term's contribution to the identification objective, summed over groups."""
    draws = max(len(v) for v in record["term_values"].values())
    totals = {f"loss_{t}": sum(row[t] for rows in record["term_values"].values() for row in rows) / draws for t in TERMS}
    whole = sum(totals.values())
    return {**totals, "prior_share": totals["loss_prior"] / whole if whole > 0 else 0.0}


def metrics(product="pi5rc"):
    """Scalar scores per experiment (pooled NRMSE per arm where the experiment scores arms) and the share of
    each term of the identification objective, read from the stage-1 fits of E1."""
    out = {}
    records = _records(product)
    for name, record in records.items():
        scores = record.get("scores", {})
        out[name] = {arm: (value["pooled"] if isinstance(value, dict) else value) for arm, value in scores.items()}
        if name == "e6":
            out[name] = {arm: v["nrmse"] for arm, v in record["arms"].items()}
            out[name]["band_error_eta"] = record["arms"]["eta"]["band_error"]
            out[name]["band_error_eta_zero"] = record["arms"]["eta_zero"]["band_error"]
        if name == "e4":
            movements = [abs(row["mean_movement_pct"]) for rows in record["H4a"]["rows"].values() for row in rows.values()]
            out[name] = {
                "max_movement_pct": max(movements),
                "tolerance_pct": record["tolerance_pct"],
                "off_schedule_ratio": max(row["ratio"] for rows in record["H4c"]["rows"].values() for row in rows.values()),
                "off_ratio_limit": record["off_ratio_limit"],
            }
    if "e1" in records:
        out["terms"] = term_totals(records["e1"])
    write(Path(product) / RESULTS / "metrics.json", out)


def significance(product="pi5rc"):
    """Every declared contrast with its p-value, Holm-adjusted where the experiment adjusts."""
    rows = []
    records = _records(product)
    for name in ("e1", "e2"):
        for row in records.get(name, {}).get("significance", []):
            rows.append({"experiment": name, **row})
    for name, keys in (("e3", ("H3a", "H3c", "H3d")), ("e6", ("H6a", "H6b")), ("e7", ("H7a", "H7b"))):
        source = records.get(name, {})
        found = {**{k: source[k] for k in keys if isinstance(source.get(k), dict)}, **source.get("contrasts", {})}
        for key in keys:
            if key in found:
                rows.append({"experiment": name, "hypothesis": key, **found[key]})
    write(Path(product) / RESULTS / "significance.json", rows)
    write(Path(product) / RESULTS / "significance_poc.json", rows)


def conclusions(record):
    """One sentence per experiment, built from the record's own numbers: it changes when they do."""
    scores, terms, out = record["scores"], record.get("terms"), {}
    for name in ("e1", "e2"):
        if name in scores:
            baselines = {a: v for a, v in scores[name].items() if a != "physics"}
            best_arm = min(baselines, key=baselines.get)
            physics = scores[name]["physics"]
            out[name.upper()] = (
                f"{name.upper()}: the frozen physics reaches a pooled NRMSE of {physics:.2f} against {baselines[best_arm]:.2f} "
                f"for the best baseline ({best_arm}), so it is {'lower' if physics < baselines[best_arm] else 'not lower'}."
            )
    if "e3" in scores:
        e3 = scores["e3"]
        out["E3"] = (
            f"E3: the full model scores {e3['full']:.2f}, the free head {e3['free_head']:.2f}, the model without the prior "
            f"{e3['no_prior']:.2f} and the single aggregate group {e3['aggregate']:.2f} NRMSE."
        )
    if "e4" in scores:
        e4 = scores["e4"]
        out["E4"] = (
            f"E4: the largest parameter movement under a shifted schedule is {e4['max_movement_pct']:.1f} per cent against a "
            f"tolerance of {e4['tolerance_pct']:.1f}, and the off-schedule ratio is {e4['off_schedule_ratio']:.3f} against {e4['off_ratio_limit']:.2f}."
        )
    if "e6" in scores:
        e6 = scores["e6"]
        out["E6"] = (
            f"E6: the spectral term gives a band error of {e6['band_error_eta']:.3f} against {e6['band_error_eta_zero']:.3f} "
            f"without it, at NRMSE {e6['eta']:.2f} and {e6['eta_zero']:.2f}."
        )
    if "e7" in scores:
        e7 = scores["e7"]
        out["E7"] = (
            f"E7: the physics alone scores {e7['physics']:.2f}, the hybrid {e7['hybrid']:.2f} and the black box {e7['blackbox']:.2f} NRMSE."
        )
    if terms:
        out["terms"] = f"Terms: the prior holds {100 * terms['prior_share']:.1f} per cent of the identification objective."
    return out


def report(product="pi5rc"):
    """One page for the reader: the scale, the pooled scores, the verdicts as the drivers computed them."""
    base = Path(product) / RESULTS
    records, values, rows = _records(product), read(base / "metrics.json"), read(base / "significance.json")
    run = read(base / "poc/run-scale.json")
    total = sum(t["seconds"] for t in run["experiments"].values())
    verdicts = {n: records[n].get("verdict") or records[n].get("verdicts") for n in records}
    summary = {
        "pilot": run["pilot"],
        "scale": {"seeds": run["seeds"], "repetitions": run["repetitions"], "bootstrap_repetitions": run["bootstrap_repetitions"]},
        "scores": {n: v for n, v in values.items() if n != "terms"},
        "terms": values.get("terms"),
        "contrasts": [
            {k: row[k] for k in ("experiment", "hypothesis", "group", "left", "right", "p_value", "adjusted_p") if k in row}
            for row in rows
        ],
        "verdicts": verdicts,
        "seconds": total,
    }
    sentences = conclusions({k: v for k, v in summary.items() if v is not None})
    lines = [
        "# Proof of concept on the model-generated toy campaign",
        "",
        (
            f"Scale: {len(run['seeds'])} seed(s) x {run['repetitions']} repetition(s), "
            f"{run['bootstrap_repetitions']} bootstrap draws; pilot: {run['pilot']}. Total {total:.0f} s. "
            "The data are simulated from the model the method fits, so a result here shows that the code recovers "
            "known parameters, not that the model describes the building."
        ),
        "",
        "## Conclusions",
        "",
        *[f"- {text}" for text in sentences.values()],
        "",
    ]
    for name in EXPERIMENTS:
        if name not in values:
            continue
        lines += [f"## {name.upper()}", "", "| Quantity | Value |", "| --- | --- |"]
        lines += [f"| {key} | {value:.4g} |" for key, value in values[name].items() if not isinstance(value, dict)]
        if verdicts.get(name):
            lines += ["", f"Verdict from the driver: {verdicts[name]}"]
        lines.append("")
    lines += ["## Contrasts", "", f"{len(rows)} contrasts recorded in `significance.json`.", ""]
    base.mkdir(parents=True, exist_ok=True)
    (base / "report.md").write_text("\n".join(lines), encoding="utf-8")
    write(base / "summary.json", summary)
