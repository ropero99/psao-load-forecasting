"""The public-level table (protocol v17 levels P1 Annex 71 and P2 NZERTF, odd/tasks/public-level.md S34 and S35): ONE table, as Markdown and
CSV, built from the records under ``<product>/Results/public/<dataset>/<case>/`` (see `public_run`) and written under
``<product>/Results/public/comparison/``.

One block per case (Annex 71 N2 and O5, NZERTF Y1 and Y2), rows persistence, LightGBM, DLinear, simple MLP, physics and hybrid. Columns: NRMSE
(percent) at 1 h and 24 h pooled; for NZERTF also at each horizon per mode label (heating, cooling, transition); the origin counts of the
validation and test blocks and the descriptive flag; the trainable or identified parameter counts as the records hold them. A block of
Annex 71 closes with the identification: the effective conductance against the heat-transfer coefficient with its relative error, its
bootstrap interval and the verdict, and the diagnostics C_m and tau against their references with the expectation written in advance. At
NZERTF the identification is declared 'not identifiable (G over COP)'.

Every cell comes from a record. An absent record, arm or field is the text ``not run``, never a number; what a record does not hold by design
is ``not recorded in the run records``. Sources: the arms of the black boxes and the physics, 1 h in ``e1`` and 24 h in ``e2`` (`scores`,
`by_mode`); the hybrid in ``e7`` (it reads exogenous inputs only, so one record serves both horizons); the origin counts, the descriptive flag
and the usable hours in the same record as the score; the parameter counts in ``parameter_counts`` of ``e1`` and ``e2``.

    python -m pi5rc_Benchmark.public_table [product]
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

CASES = (("annex71", "N2"), ("annex71", "O5"), ("nzertf", "Y1"), ("nzertf", "Y2"))
NOT_RUN = "not run"
NOT_RECORDED = "not recorded in the run records"
NOT_IDENTIFIABLE = "not identifiable (G over COP)"
NO_ORIGINS = "no origins"
HORIZONS = (("1h", "e1"), ("24h", "e2"))
LABELS = (("heating", "heating"), ("cooling", "cooling"), ("transition", "other"))  # the record's label 'other' is the transition months
ARMS = (("persistence", "Persistence"), ("lightgbm", "LightGBM"), ("dlinear", "DLinear"), ("mlp_data_only_simple", "Simple MLP"),
        ("physics", "Physics"), ("hybrid", "Hybrid"))
NOTES = (
    "One house per dataset: Annex 71 is one pair of twin houses and NZERTF one house, so no result is an inference across buildings; each case is its own block.",
    "Annex 71 N2 is fitted on the winter main experiment and tested in spring; its validation and test blocks are other seasons than its training block. O5 has only its extended segment (the coheating masked), so its identification is reported as such.",
    "NZERTF: the setpoint of each hour is 21 C when the outdoor temperature is below 21 C and 24 C otherwise (an hourly setpoint rule); the dead band between 21 and 24 C, where the heat pump is probably off, is ignored and the model overestimates the load there. The months (heating December to March, cooling June to September, transition otherwise) only label the hours so that the scores are reported per mode; the per-mode score is over the origins whose first target hour carries the label.",
    "Masks: every hour with a flagged or missing load or outdoor temperature is masked, no row is deleted; fits are weighted by the usable hours, and the origins, the scores and the tests use only the valid daily origins (a 168 h context inside one contiguous segment and 24 target hours with no masked hour).",
    "Tests with fewer than about 20 origins are descriptive (test origins counted): the descriptive flag marks them, and a significance reading of such a block is not a verdict.",
    "Black boxes carry no physical parameters: the identification is not applicable to them, which the proposal declares as an advantage of the proposal. Baseline parameter counts are those the records hold; LightGBM and DLinear counts are not recorded.",
    "Black boxes use past consumption at 1 h (the previous hour is known), which is an advantage of the black boxes; the physics and the hybrid read exogenous inputs only, so their 24 h window is the same at both horizons and the hybrid has one value.",
    "NRMSE is 100 times the RMSE over the mean measured load of the origins' windows, averaged over the draws of the scale of the run (`run-scale.json`); the same seeds and the same valid origins serve every row of a case.",
    "Arms not run at the public levels: the unbounded data-only network of E7 and the contrast H7c (the network has no valid-hour argument and H7c needs the cubic profile, undefined on masked data), and the reference arms profile_cubic and seasonal_naive_168; E0, E3, E6 and E8 do not run at these levels.",
    "Identification (Annex 71): the effective conductance in W/K against the measured heat-transfer coefficient (107 W/K N2, 103 W/K O5), tolerance 25 per cent, with the interval of the block bootstrap of the training days; C_m and tau are diagnostics without threshold, and the disagreement with their references is written in advance (the prior is centred on 4.5 h, the reference is about 170 h).",
)


def load_records(base):
    """{(dataset, case): {experiment: record}} from ``<base>/<dataset>/<case>/<experiment>.json`` (the run stamp under 'run-scale'); absent files are skipped."""
    base = Path(base)
    out = {}
    for dataset, case in CASES:
        folder = base / dataset / case
        out[(dataset, case)] = {}
        if folder.is_dir():
            for path in sorted(folder.glob("*.json")):
                out[(dataset, case)][path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


SCALE_KEYS = ("mode", "seeds", "repetitions", "bootstrap_repetitions")


def check_one_scale(records):
    """Refuse a table whose records were not all run at one scale (S36 M2): every record carries its `scale` (mode, seeds, repetitions,
    bootstrap repetitions, commit) and each case its `run-scale` stamp; two that disagree on a key they both hold are mixed scales
    (a pilot beside a declared run, another seed list), whatever the case. Records without a scale (written before S36) are not compared."""
    found = []
    for (dataset, case), recs in records.items():
        for name, record in recs.items():
            scale = record if name == "run-scale" else _get(record, "scale")
            if isinstance(scale, dict):
                found.append((f"{dataset}/{case} {name}", scale))
    if not found:
        return
    first = next((f for f in found if all(k in f[1] for k in SCALE_KEYS)), found[0])
    for label, scale in found:
        if any(k in scale and k in first[1] and scale[k] != first[1][k] for k in SCALE_KEYS):
            show = lambda sc: {k: sc.get(k) for k in SCALE_KEYS}
            raise ValueError(f"mixed scales in the public records: {label} {show(scale)} disagrees with {first[0]} {show(first[1])}; "
                             "run every case at one scale before building the table")


def _get(record, *path):
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def _number(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf") else None


def _or_not_run(x):
    return x if _number(x) is not None else NOT_RUN


def _source(arm, recs, experiment):
    """The record that holds the arm for this horizon: E7 for the hybrid, the E1 or E2 record for the others, None when it lacks the arm."""
    record = recs.get("e7" if arm == "hybrid" else experiment)
    return record if _get(record, "scores", arm) is not None else None


def _score(arm, recs, experiment):
    return _or_not_run(_get(_source(arm, recs, experiment), "scores", arm, "pooled"))


def _mode_cell(arm, recs, experiment, label):
    record = _source(arm, recs, experiment)
    if record is None or not isinstance(record.get("by_mode"), dict):
        return NOT_RUN
    block = record["by_mode"].get(label)
    if block is None:
        return NO_ORIGINS
    return _or_not_run(_get(block, "scores", arm))


def _meta(arm, recs):
    """(origin counts, descriptive flag) from the record the row's score comes from: E2 then E1 (E7 for the hybrid)."""
    for experiment in ("e2", "e1"):
        record = _source(arm, recs, experiment)
        if record is not None:
            counts = _get(record, "public", "origin_counts")
            flag = record.get("descriptive_only")
            return (dict(counts) if isinstance(counts, dict) else NOT_RUN), (flag if isinstance(flag, bool) else NOT_RUN)
    return NOT_RUN, NOT_RUN


def _identified(recs):
    return _number(_get(recs.get("e1"), "parameter_counts", "physics_identified")) or _number(_get(recs.get("e2"), "parameter_counts", "physics_identified"))


def _params(arm, recs):
    present = [_source(arm, recs, exp) is not None for _, exp in HORIZONS]
    if not any(present):
        return NOT_RUN
    if arm == "persistence":
        return "0"
    if arm in ("lightgbm", "dlinear"):
        return NOT_RECORDED
    if arm == "mlp_data_only_simple":
        each = []
        for _, exp in HORIZONS:
            per_group = _get(recs.get(exp), "parameter_counts", "mlp_data_only_simple")
            each.append(next(iter(per_group.values())) if isinstance(per_group, dict) and per_group else None)
        return " and ".join(f"{NOT_RUN if n is None else n} trainable at {h}" for n, (h, _) in zip(each, HORIZONS))
    n = _identified(recs)
    identified = NOT_RECORDED if n is None else f"{int(n)} identified"
    if arm == "physics":
        return identified
    return f"{identified} (frozen physics), corrector trainable: {NOT_RECORDED}"


def _row(arm, name, recs, nzertf):
    origins, descriptive = _meta(arm, recs)
    by_mode = {}
    if nzertf:
        by_mode = {f"{h}_{label}": _mode_cell(arm, recs, exp, record_label) for h, exp in HORIZONS for label, record_label in LABELS}
    return {"key": arm, "arm": name, "nrmse": {h: _score(arm, recs, exp) for h, exp in HORIZONS}, "by_mode": by_mode, "origins": origins,
            "descriptive": descriptive, "params": _params(arm, recs)}


def _identification(dataset, recs):
    if dataset != "annex71":
        return {"status": NOT_IDENTIFIABLE}
    record = recs.get("identification")
    if not isinstance(record, dict) or not record.get("verdict"):
        return {"status": NOT_RUN}
    interval = _get(record, "bootstrap", "interval_g_eff_w_per_k")
    interval_e = _get(record, "bootstrap", "interval_relative_error")
    reference = _get(record, "reference", "g_eff_w_per_k")
    return {
        "status": record["verdict"], "reason": record.get("verdict_reason", NOT_RUN),
        "g_eff_w_per_k": _or_not_run(record.get("g_eff_w_per_k")), "reference_w_per_k": _or_not_run(reference),
        "relative_error": _or_not_run(record.get("relative_error")), "tolerance": _or_not_run(_get(record, "reference", "tolerance")),
        "interval_g_eff_w_per_k": interval if isinstance(interval, list) else NOT_RUN,
        "interval_relative_error": interval_e if isinstance(interval_e, list) else NOT_RUN,
        "repetitions": _or_not_run(_get(record, "bootstrap", "repetitions")), "successful": _or_not_run(_get(record, "bootstrap", "successful")),
        "c_m_kwh_per_k": _or_not_run(_get(record, "diagnostics", "c_m_kwh_per_k")),
        "c_m_reference_kwh_per_k": _or_not_run(_get(record, "diagnostics", "c_m_reference_kwh_per_k")),
        "tau_h": _or_not_run(_get(record, "diagnostics", "tau_h")), "tau_reference_h": _or_not_run(_get(record, "diagnostics", "tau_reference_h")),
        "expectation": _get(record, "diagnostics", "expectation") or NOT_RUN,
        "scope_note": _get(record, "scope", "note") or "",
    }


def _block(dataset, case, recs):
    nzertf = dataset == "nzertf"
    usable, mode_origins = NOT_RUN, {label: NOT_RUN for label, _ in LABELS}
    for experiment in ("e2", "e1", "e7"):
        record = recs.get(experiment)
        if usable == NOT_RUN and isinstance(_get(record, "public", "usable_hours"), dict):
            usable = dict(record["public"]["usable_hours"])
        if nzertf and isinstance(_get(record, "by_mode"), dict) and all(v == NOT_RUN for v in mode_origins.values()):
            mode_origins = {label: _or_not_run(_get(record["by_mode"], rl, "origins")) if rl in record["by_mode"] else 0 for label, rl in LABELS}
    stamp = recs.get("run-scale")
    run = {k: stamp.get(k) for k in ("mode", "seeds", "repetitions", "bootstrap_repetitions")} if isinstance(stamp, dict) else NOT_RUN
    return {"dataset": dataset, "case": case, "by_mode": nzertf, "usable_hours": usable, "mode_origins": mode_origins if nzertf else {}, "run": run,
            "rows": [_row(arm, name, recs, nzertf) for arm, name in ARMS], "identification": _identification(dataset, recs)}


def build_table(records):
    """{"cases": [block], "notes": [...]} from {(dataset, case): {experiment: record}}; a case, record, arm or field not given is not run.
    Raises ValueError for records of mixed scales (`check_one_scale`)."""
    check_one_scale(records)
    return {"cases": [_block(d, c, records.get((d, c)) or {}) for d, c in CASES], "notes": list(NOTES)}


def _fmt(x):
    return f"{x:.2f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _percent(x):
    return f"{100 * x:.1f} %" if isinstance(x, (int, float)) else str(x)


def _counts(origins):
    return origins if isinstance(origins, str) else f"{origins.get('validation', NOT_RUN)} / {origins.get('test', NOT_RUN)}"


def _flag(descriptive):
    return descriptive if isinstance(descriptive, str) else ("descriptive" if descriptive else "no")


def _interval(x, formatter):
    return x if isinstance(x, str) else f"[{formatter(x[0])}, {formatter(x[1])}]"


def _identification_lines(b):
    i = b["identification"]
    if i["status"] in (NOT_RUN, NOT_IDENTIFIABLE):
        return ["**Identification**: " + i["status"], ""]
    lines = [f"**Identification** (effective conductance against the heat-transfer coefficient): verdict **{i['status']}** ({i['reason']})", "",
             f"- G_eff: {_fmt(i['g_eff_w_per_k'])} W/K against {_fmt(i['reference_w_per_k'])} W/K; relative error {_percent(i['relative_error'])}, tolerance {_percent(i['tolerance'])}",
             f"- Bootstrap interval ({i['repetitions']} refits, {i['successful']} successful): G_eff {_interval(i['interval_g_eff_w_per_k'], _fmt)} W/K, relative error {_interval(i['interval_relative_error'], _percent)}",
             f"- Diagnostics without threshold: C_m {_fmt(i['c_m_kwh_per_k'])} kWh/K against {_fmt(i['c_m_reference_kwh_per_k'])}; tau {_fmt(i['tau_h'])} h against {_fmt(i['tau_reference_h'])} h",
             f"- Expectation written in advance: {i['expectation']}"]
    if i["scope_note"]:
        lines.append(f"- Scope: {i['scope_note']}")
    return [*lines, ""]


def render_markdown(table):
    lines = ["# Public-level table", "",
             "One block per case (protocol v17 levels P1 Annex 71 and P2 NZERTF). Every cell comes from a run record; `not run` marks an absent record, arm or case. NRMSE in percent.", ""]
    for b in table["cases"]:
        head = ["Arm", "NRMSE 1 h pooled", "NRMSE 24 h pooled"]
        if b["by_mode"]:
            head += [f"NRMSE {h.replace('h', ' h')} {label}" for h in ("1h", "24h") for label, _ in LABELS]
        head += ["Origins validation / test", "Descriptive", "Trainable or identified parameters"]
        lines += [f"## {b['dataset']} {b['case']}", ""]
        run = b["run"] if isinstance(b["run"], str) else f"{b['run']['mode']} scale, seeds {b['run']['seeds']}, {b['run']['repetitions']} repetitions, bootstrap {b['run']['bootstrap_repetitions']}"
        usable = b["usable_hours"] if isinstance(b["usable_hours"], str) else ", ".join(f"{k} {v}" for k, v in b["usable_hours"].items())
        lines += [f"Run: {run}. Usable hours per block: {usable}."]
        if b["by_mode"]:
            lines += ["Test origins per mode label: " + ", ".join(f"{k} {v}" for k, v in b["mode_origins"].items()) + "."]
        lines += ["", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        for r in b["rows"]:
            cells = [_fmt(r["nrmse"]["1h"]), _fmt(r["nrmse"]["24h"])]
            if b["by_mode"]:
                cells += [_fmt(r["by_mode"][f"{h}_{label}"]) for h in ("1h", "24h") for label, _ in LABELS]
            cells += [_counts(r["origins"]), _flag(r["descriptive"]), r["params"]]
            lines.append("| " + " | ".join([r["arm"], *cells]) + " |")
        lines += ["", *_identification_lines(b)]
    lines += ["## Notes", "", *[f"- {note}" for note in table["notes"]], ""]
    return "\n".join(lines)


IDENTIFICATION_COLUMNS = ("identification", "g_eff_w_per_k", "reference_w_per_k", "g_eff_relative_error", "g_eff_interval_low", "g_eff_interval_high",
                          "c_m_kwh_per_k", "tau_h")
CSV_COLUMNS = ("dataset", "case", "arm", "nrmse_1h_pooled", "nrmse_24h_pooled",
               *(f"nrmse_{h}_{label}" for h in ("1h", "24h") for label, _ in LABELS),
               "origins_validation", "origins_test", "descriptive", "parameters", *IDENTIFICATION_COLUMNS)


def render_csv(table):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for b in table["cases"]:
        i = b["identification"]
        interval = i.get("interval_g_eff_w_per_k", NOT_RUN)
        ident = {"identification": i["status"], "g_eff_w_per_k": i.get("g_eff_w_per_k", ""), "reference_w_per_k": i.get("reference_w_per_k", ""),
                 "g_eff_relative_error": i.get("relative_error", ""), "g_eff_interval_low": interval if isinstance(interval, str) else interval[0],
                 "g_eff_interval_high": interval if isinstance(interval, str) else interval[1], "c_m_kwh_per_k": i.get("c_m_kwh_per_k", ""), "tau_h": i.get("tau_h", "")}
        if i["status"] in (NOT_RUN, NOT_IDENTIFIABLE):
            ident.update({k: i["status"] for k in IDENTIFICATION_COLUMNS[1:]})
        for r in b["rows"]:
            origins = r["origins"]
            line = {"dataset": b["dataset"], "case": b["case"], "arm": r["arm"], "nrmse_1h_pooled": r["nrmse"]["1h"], "nrmse_24h_pooled": r["nrmse"]["24h"],
                    "origins_validation": origins if isinstance(origins, str) else origins.get("validation", NOT_RUN),
                    "origins_test": origins if isinstance(origins, str) else origins.get("test", NOT_RUN),
                    "descriptive": r["descriptive"], "parameters": r["params"], **ident}
            for h in ("1h", "24h"):
                for label, _ in LABELS:
                    line[f"nrmse_{h}_{label}"] = r["by_mode"].get(f"{h}_{label}", "n/a, one mode" if not b["by_mode"] else NOT_RUN)
            writer.writerow(line)
    return out.getvalue()


def write_table(product="pi5rc", out_dir=None):
    """Read ``<product>/Results/public`` and write ``public-table.md`` and ``public-table.csv`` under ``<product>/Results/public/comparison``
    (or `out_dir`). Returns the two paths."""
    base = Path(product) / "Results" / "public"
    table = build_table(load_records(base))
    folder = Path(out_dir) if out_dir else base / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    md, csv_path = folder / "public-table.md", folder / "public-table.csv"
    md.write_text(render_markdown(table), encoding="utf-8")
    csv_path.write_text(render_csv(table), encoding="utf-8")
    return [md, csv_path]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for path in write_table(argv[0] if argv else "pi5rc"):
        print(path)


if __name__ == "__main__":
    main()
