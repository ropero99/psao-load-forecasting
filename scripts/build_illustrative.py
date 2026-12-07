"""Illustrative records of the manuscript's Results: what the PSAO does at its basic stages, before any aggregate metric.

Writes three records under pi5rc/Results/illustrative/, each read by scripts/paper_figures.py:

- representation.json: the exact additive explanation of (Ec. 31), the four parts of the day-ahead PSAO forecast over
  one week of test origins of a toy world and of a campus group, and the per-bin multiple coherence of (Ec. 28) of a
  toy world of each kind and of the same campus group, against the threshold of the reading rule (Ec. 29);
- profile.json: the profile log-likelihood of the time constant of the Kalman grey-box (E12) on a toy world and on the
  same campus group, with its 95 % interval, the interval of the reading rule and, for the toy world, the true value;
- forecasts.json: one week of day-ahead forecasts from seven consecutive test origins after a 168 h input window, the
  measured load, the PSAO with an empirical band and the three stronger comparators of E14 (the seasonal Kalman
  grey-box, SARIMAX and the tuned LightGBM, the last as the mean over its 20 draws).

Nothing is retrained. Where each value comes from:
- the comparators of E14 and their test forecasts: the per-unit checkpoints of the full-v23 run (`_comparator_task`);
- the PSAO of E14 and its test forecasts: the per-unit checkpoints of the full-v23 run (`_psao_task`). Its additive
  parts and its validation forecasts (for the band) come from `experiment_e10.unit_arms` and
  `pi5rc.assimilation.physics_bases`, the deterministic computation every run makes, recomputed in memory under
  single-threaded BLAS; the recomputed test forecasts must equal the checkpointed ones within TOLERANCE;
- the profile of the Kalman grey-box: the E12 record of full-v22 (`levels.<L>.fits.<unit>.profile`), whose recomputed
  95 % interval must equal the recorded `profile_interval`;
- the coherence spectra: `pi5rc.frequency_reading.multiple_coherence` on the inputs E9 used, whose mean over the
  selected bins must equal the coherence the E9 record of full-v18 holds; the threshold is read from that record.
Every unit NRMSE these records quote is recomputed from the forecasts and must equal the run record within TOLERANCE;
a record whose check fails is not written.

Representative examples (the setup's illustrative instruments), never the best run:
- the toy world of E14 and of E12: the always-conditioned world (a known linear structure) whose day-ahead PSAO NRMSE is
  the lower median of its kind in that experiment's record;
- the campus group: the group whose day-ahead PSAO NRMSE in the E14 record is closest to the pooled campus value;
- the toy worlds of E9: per kind (always-conditioned, scheduled), the world whose mean coherence is the lower median;
- the week: the seven consecutive test origins whose day-ahead PSAO NRMSE is the lower median over every such week.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/build_illustrative.py
(needs the workspace datasets and the untracked checkpoints of full-v23).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PRODUCT = ROOT / "pi5rc"
R = PRODUCT / "Results"
OUT = R / "illustrative"
E9_RECORD, E12_RECORD, E14_RECORD = "full-v18/e9.json", "full-v22/e12.json", "full-v23/e14.json"
E14_FOLDER = R / "full-v23/checkpoints/d385490ed1/e14"
TOLERANCE = 1e-9
WEEK = 7  # consecutive daily origins: 168 h of day-ahead forecasts
BAND = (0.05, 0.95)  # the empirical band: per-lead quantiles of the validation residuals
COMPARATORS = {"kalman_seasonal": "Seasonal Kalman grey-box", "sarimax": "SARIMAX", "lightgbm_tuned": "Tuned LightGBM"}
PARTS = {"calendar": "Calendar", "weather_direct": "Direct weather", "thermal_memory": "Thermal memory",
         "assimilated_correction": "Autoregressive correction"}
MODE = "day_ahead"
PRIMARY = "assimilated_memory"


# ---------------------------------------------------------------------------------------------------------------
# Pure helpers (no data, no run): the selection criteria, the band, the interval, the spectrum
# ---------------------------------------------------------------------------------------------------------------

def lower_median_key(values):
    """The key whose value is the lower median of `values` (ties broken by key): (n - 1) // 2 of the sorted order."""
    if not values:
        raise ValueError("no candidates to choose from")
    ranked = sorted(values, key=lambda k: (values[k], str(k)))
    return ranked[(len(ranked) - 1) // 2]


def closest_key(values, target):
    """The key whose value is closest to `target` (ties broken by key)."""
    if not values:
        raise ValueError("no candidates to choose from")
    return min(values, key=lambda k: (abs(values[k] - target), str(k)))


def nrmse(pred, meas):
    """NRMSE in per cent of the mean measured value, over every finite hour (the pi5rc score)."""
    pred, meas = np.asarray(pred, dtype=float), np.asarray(meas, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(meas)
    return float(100.0 * np.sqrt(np.mean((pred[ok] - meas[ok]) ** 2)) / np.mean(meas[ok]))


def week_starts(origins, width=WEEK, step=24):
    """Indices i such that origins[i:i + width] are consecutive daily origins."""
    origins = np.asarray(origins, dtype=int)
    return [i for i in range(len(origins) - width + 1) if np.all(np.diff(origins[i:i + width]) == step)]


def median_week(pred, meas, origins, width=WEEK):
    """(start index, NRMSE) of the week of consecutive origins whose NRMSE is the lower median over every such week."""
    starts = week_starts(origins, width)
    if not starts:
        raise ValueError(f"no run of {width} consecutive daily origins")
    scores = {i: nrmse(np.asarray(pred)[i:i + width], np.asarray(meas)[i:i + width]) for i in starts}
    start = lower_median_key(scores)
    return start, scores[start]


def empirical_band(pred, meas, quantiles=BAND):
    """Per-lead (low, high) offsets: the quantiles of measured minus forecast over the origins, one per lead hour."""
    residual = np.asarray(meas, dtype=float) - np.asarray(pred, dtype=float)
    low, high = np.nanquantile(residual, quantiles, axis=0)
    return low, high


def profile_interval(taus, loglik, cut, converged=None):
    """(low, high) of the time constants whose profile deviance 2 (max - loglik) is at most `cut`, over the converged
    points; None when no point is finite."""
    taus, loglik = np.asarray(taus, dtype=float), np.asarray(loglik, dtype=float)
    ok = np.isfinite(loglik) if converged is None else np.isfinite(loglik) & np.asarray(converged, dtype=bool)
    if not ok.any():
        return None
    inside = ok & (2.0 * (np.max(loglik[ok]) - loglik) <= cut)
    return float(taus[inside].min()), float(taus[inside].max())


def coherence_spectrum(y, inputs, valid, L, upper_period):
    """Per-bin multiple coherence (Ec. 28) over every DFT bin with period >= upper_period, NaN at the bins the reading
    excludes (each daily harmonic and its neighbours); returns (periods in hours, coherence, mean over the selected
    bins, Welch segments)."""
    from pi5rc.frequency_reading import multiple_coherence, selected_bins

    bins = selected_bins(L, upper_period)
    values, welch = multiple_coherence(y, inputs, valid, L, bins)
    if values is None:
        raise ValueError("too few Welch segments for the coherence")
    every = np.arange(1, L // 2 + 1)
    every = every[L / every >= upper_period - 1e-9]
    spectrum = np.full(len(every), np.nan)
    spectrum[np.searchsorted(every, bins)] = values
    return (L / every).tolist(), [None if np.isnan(v) else float(v) for v in spectrum], float(values.mean()), int(welch)


def check(name, recorded, recomputed, tolerance=TOLERANCE):
    """The alignment entry of one reproduced number; raises when it is not reproduced."""
    gap = abs(float(recorded) - float(recomputed))
    if gap > tolerance * max(1.0, abs(float(recorded))):
        raise ValueError(f"{name}: recorded {recorded!r}, recomputed {recomputed!r}")
    return {"check": name, "recorded": float(recorded), "recomputed": float(recomputed), "tolerance": tolerance}


def _list(values):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(values, dtype=float).ravel()]


def _rel(path):
    return str(Path(path).relative_to(ROOT))


# ---------------------------------------------------------------------------------------------------------------
# Readers of the stored runs
# ---------------------------------------------------------------------------------------------------------------

def checkpoint(folder, fn_name, draw):
    """(value, path) of the one checkpoint of `fn_name` for this draw in `folder` (the context digest is the run's)."""
    from pi5rc_Benchmark.draws_exec import digest_of

    found = sorted(Path(folder).glob(f"{fn_name}-*-{digest_of(draw)}.pkl"))
    if len(found) != 1:
        raise FileNotFoundError(f"{fn_name} {draw}: {len(found)} checkpoints in {_rel(folder)}")
    return pickle.loads(found[0].read_bytes()), found[0]


def record(name):
    return json.loads((R / name).read_text())


def choose_units(e12, e14):
    """The representative units and the reason each was chosen."""
    t14 = e14["levels"]["T"]["nrmse"][MODE][PRIMARY]["group"]
    toy14 = lower_median_key({u: v for u, v in t14.items() if u.startswith("always-")})
    t12 = e12["levels"]["T"]["nrmse"][MODE][PRIMARY]["group"]
    toy12 = lower_median_key({u: v for u, v in t12.items() if u.startswith("always-")})
    c14 = e14["levels"]["C"]["nrmse"][MODE][PRIMARY]
    group = closest_key(c14["group"], c14["pooled"])
    return {
        "toy_e14": {"unit": toy14, "criterion": "always-conditioned world of E14 whose day-ahead PSAO NRMSE is the "
                    "lower median of its kind", "nrmse": t14[toy14]},
        "toy_e12": {"unit": toy12, "criterion": "always-conditioned world of E12 whose day-ahead PSAO NRMSE is the "
                    "lower median of its kind", "nrmse": t12[toy12]},
        "campus": {"unit": group, "criterion": "campus group whose day-ahead PSAO NRMSE in E14 is closest to the "
                   "pooled campus value", "nrmse": c14["group"][group], "pooled": c14["pooled"]},
    }


def e14_unit(level, name, root):
    """The unit of E14 (levels T and C as E10 builds them), its PSAO recomputed, and its checkpointed rows."""
    from pi5rc import assimilation as asm
    from pi5rc_Benchmark import experiment_e10 as e10

    seeds = [int(name.rsplit("-", 1)[1])] if level == "T" else e10.TOY_SEEDS
    unit = e10._units_of(level, root, seeds)[name]
    ours = e10.unit_arms(unit)
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    y = load if unit["valid"] is None else np.where(unit["valid"], load, np.nan)
    built = asm.physics_bases(y, unit["inputs"], unit["calendar"], unit["fit_mask"])
    psao, psao_path = checkpoint(E14_FOLDER, "_psao_task", {"level": level, "unit": name})
    comps = {arm: checkpoint(E14_FOLDER, "_comparator_task", {"level": level, "unit": name, "arm": arm})
             for arm in COMPARATORS}
    return unit, ours, built, psao, psao_path, comps


# ---------------------------------------------------------------------------------------------------------------
# The three records
# ---------------------------------------------------------------------------------------------------------------

def unit_week(level, name, root, e14):
    """Forecasts and additive parts of one unit over its median week, with every alignment check."""
    from pi5rc import explanation
    from pi5rc_Benchmark import experiment_e10 as e10

    unit, ours, built, psao, psao_path, comps = e14_unit(level, name, root)
    origins = unit["origins"]["test"]
    meas = np.asarray(psao["meas"], dtype=float)
    pred = np.asarray(psao["psao"][MODE], dtype=float)
    checks = [check(f"{level}/{name} PSAO test forecast (max abs gap to the checkpoint)", 0.0,
                    float(np.nanmax(np.abs(ours["preds"]["test"][MODE][PRIMARY] - pred)))),
              check(f"{level}/{name} measured test windows (max abs gap)", 0.0,
                    float(np.nanmax(np.abs(ours["meas"]["test"] - meas)))),
              check(f"{level}/{name} PSAO NRMSE", e14["levels"][level]["nrmse"][MODE][PRIMARY]["group"][name],
                    e10.unit_nrmse(pred, meas))]
    comp_pred = {}
    for arm, (row, _) in comps.items():
        if row.get("preds") is None:
            raise ValueError(f"{level}/{name} {arm}: no test forecast in its checkpoint")
        p = np.asarray(row["preds"][MODE], dtype=float)
        checks.append(check(f"{level}/{name} {arm} NRMSE", e14["levels"][level]["nrmse"][MODE][arm]["group"][name],
                            e10.unit_nrmse(p, meas)))
        comp_pred[arm] = p.mean(axis=0) if p.ndim == 3 else p  # the tuned LightGBM: the mean over its draws
    start, week_nrmse = median_week(pred, meas, origins)
    sl = slice(start, start + WEEK)
    first = int(origins[start])
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    stamps = unit["campaign"].timestamps
    low, high = empirical_band(ours["preds"]["validation"][MODE][PRIMARY], ours["meas"]["validation"])
    targets = origins[:, None] + np.arange(pred.shape[1])
    pieces = explanation.decompose(built["bases"]["memory"], pred, targets)
    week = {
        "level": level, "unit": name, "regime": unit["regime"],
        "first_origin": str(stamps[first]), "origins": [int(o) for o in origins[sl]],
        "week_start_index": int(start), "week_nrmse_psao": week_nrmse,
        "input_hours": list(range(-168, 0)), "input": _list(load[first - 168:first]),
        "output_hours": list(range(WEEK * pred.shape[1])),
        "target": _list(meas[sl]),
        "predictions": {"PSAO": _list(pred[sl]), **{COMPARATORS[a]: _list(comp_pred[a][sl]) for a in COMPARATORS}},
        "band": {"name": "PSAO", "quantiles": list(BAND), "low": _list(pred[sl] + low), "high": _list(pred[sl] + high),
                 "validation_origins": int(len(unit["origins"]["validation"]))},
        "parts": {PARTS[k]: _list(v[sl]) for k, v in pieces.items()},
        "nrmse": {"PSAO": e10.unit_nrmse(pred, meas),
                  **{COMPARATORS[a]: e10.unit_nrmse(comps[a][0]["preds"][MODE], meas) for a in COMPARATORS}},
        "truth_tau": (unit.get("truth") or {}).get("tau"),
        "sources": {"psao": _rel(psao_path), **{a: _rel(p) for a, (_, p) in comps.items()}},
    }
    return week, checks


def coherence_rows(root, e9, group):
    """The per-bin coherence of the median toy world of each kind (E9) and of the campus group, with the threshold."""
    from pi5rc.frequency_reading import SEGMENT_LENGTH, UPPER_PERIOD
    from pi5rc_Benchmark.data_loader import load_campaign
    from pi5rc_Benchmark.toy_frf import split_masks, toy_world

    rows, checks = [], []
    for kind in ("always", "scheduled"):
        worlds = {w["seed"]: w for w in e9["T"]["worlds"] if w["kind"] == kind and w.get("finished")}
        seed = lower_median_key({s: w["coherence"] for s, w in worlds.items()})
        world = toy_world(int(seed), kind)
        fit_mask, _ = split_masks(len(world["load"]))
        periods, spectrum, mean, welch = coherence_spectrum(world["load"], world["weather"], fit_mask,
                                                            SEGMENT_LENGTH, UPPER_PERIOD)
        checks.append(check(f"E9 T {kind}-{seed} mean coherence", worlds[seed]["coherence"], mean))
        rows.append({"label": f"Toy world, {kind}",
                     "unit": f"{kind}-{seed}", "criterion": "lower median of the mean coherence of its kind",
                     "periods_h": periods, "coherence": spectrum, "mean": mean,
                     "threshold": worlds[seed]["threshold"], "read": bool(worlds[seed]["read"]), "welch_segments": welch})
    campaign = load_campaign(root)
    entry = next(g for g in e9["C"]["groups"] if g["group"] == group)
    y = np.asarray(campaign.groups[group], dtype=float)
    u = np.asarray(campaign.outdoor, dtype=float)
    train = np.zeros(len(y), bool)
    train[campaign.blocks["train"]] = True
    fit_mask = np.isfinite(y) & np.isfinite(u) & train
    periods, spectrum, mean, welch = coherence_spectrum(y, np.where(np.isfinite(u), u, 0.0), fit_mask,
                                                        entry["L"], UPPER_PERIOD)
    checks.append(check(f"E9 C {group} mean coherence", entry["frequency"]["coherence"], mean))
    rows.append({"label": f"Campus group {group}", "unit": group, "criterion": "the campus group of the other panels",
                 "periods_h": periods, "coherence": spectrum, "mean": mean, "threshold": entry["threshold"],
                 "read": bool(entry["read"]), "welch_segments": welch})
    return rows, checks


def profile_rows(e12, toy, group):
    """The Kalman grey-box profile of the toy world and the campus group, with both intervals."""
    cut = float(e12["design"]["profile_cut"])
    units = e12["levels"]["T"].get("units", {})
    rows, checks = [], []
    for level, name, label in (("T", toy, "Toy world, always conditioned"), ("C", group, f"Campus, group {group}")):
        fit = e12["levels"][level]["fits"][name]
        prof = fit["profile"]
        interval = profile_interval(prof["taus"], prof["loglik"], cut, prof["converged"])
        for i, side in enumerate(("low", "high")):
            checks.append(check(f"E12 {level}/{name} profile interval {side}", fit["profile_interval"][i], interval[i]))
        ll = np.asarray(prof["loglik"], dtype=float)
        ok = np.isfinite(ll) & np.asarray(prof["converged"], dtype=bool)
        top = float(np.max(ll[ok]))
        decisions = (fit.get("e9_reading") or {}).get("decisions")
        reading = decisions[0] if decisions else fit.get("e9_reading")
        rows.append({"label": label, "level": level, "unit": name, "taus": [float(t) for t in prof["taus"]],
                     "relative_loglik": [float(v - top) if k else None for v, k in zip(ll, ok)],
                     "cut": cut, "interval": list(interval), "tau": fit["tau"],
                     "reading_rule": {"tau": reading.get("tau"), "ci": reading.get("ci"), "read": reading.get("read")},
                     "truth_tau": (units.get(name, {}).get("truth") or {}).get("tau")})
    return rows, checks


def build(root):
    e9, e12, e14 = record(E9_RECORD), record(E12_RECORD), record(E14_RECORD)
    chosen = choose_units(e12, e14)
    toy_week, c1 = unit_week("T", chosen["toy_e14"]["unit"], root, e14)
    campus_week, c2 = unit_week("C", chosen["campus"]["unit"], root, e14)
    coherence, c3 = coherence_rows(root, e9, chosen["campus"]["unit"])
    profile, c4 = profile_rows(e12, chosen["toy_e12"]["unit"], chosen["campus"]["unit"])
    if profile[0]["truth_tau"] is None:
        from pi5rc_Benchmark import experiment_e10 as e10

        name = chosen["toy_e12"]["unit"]
        profile[0]["truth_tau"] = e10.toy_units([int(name.rsplit("-", 1)[1])])[name]["truth"]["tau"]
    common = {"script": "scripts/build_illustrative.py", "selection": chosen,
              "records": {"e9": f"Results/{E9_RECORD}", "e12": f"Results/{E12_RECORD}", "e14": f"Results/{E14_RECORD}"}}
    return {
        "representation": {**common, "note": "Exact additive explanation (Ec. 31) of the day-ahead PSAO forecast over "
                           "the median week, and the per-bin multiple coherence (Ec. 28) against the threshold of the "
                           "reading rule (Ec. 29).", "decomposition": [
                               {k: toy_week[k] for k in ("level", "unit", "regime", "first_origin", "output_hours",
                                                         "target", "parts", "truth_tau")},
                               {k: campus_week[k] for k in ("level", "unit", "regime", "first_origin", "output_hours",
                                                            "target", "parts")}],
                           "coherence": coherence, "alignment": c1[:1] + c2[:1] + c3},
        "profile": {**common, "note": "Profile log-likelihood of the time constant of the Kalman grey-box (E12), "
                    "relative to its maximum, with its 95 % interval (deviance at most the cut) and the interval of "
                    "the coherence reading rule.", "rows": profile, "alignment": c4},
        "forecasts": {**common, "note": "Day-ahead forecasts from seven consecutive test origins after the 168 h "
                      "input window; the band is the PSAO forecast plus the 5 and 95 % quantiles, per lead hour, of "
                      "its day-ahead residuals on the validation origins (an empirical 90 % band); the tuned LightGBM "
                      "is the mean of its 20 draws.", "examples": [toy_week, campus_week], "alignment": c1 + c2},
    }


def main():
    for name in ("PI5RC_FIT_CACHE_DIR", "PI5RC_CHECKPOINT_DIR"):  # read-only: no cache or checkpoint is written
        os.environ.pop(name, None)
    from threadpoolctl import threadpool_limits

    from pi5rc_Benchmark.poc import datasets_root

    with threadpool_limits(limits=1):  # the single-threaded BLAS of the declared runs' workers
        out = build(datasets_root(PRODUCT))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in out.items():
        (OUT / f"{name}.json").write_text(json.dumps(body, indent=1) + "\n")
        print("wrote", _rel(OUT / f"{name}.json"), f"({len(body['alignment'])} checks reproduced)")


if __name__ == "__main__":
    main()
