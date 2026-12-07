"""The final comparison table of the toy (S17 to S19 of the toy-gate task): ONE table, as Markdown and CSV, built from the run
records under ``<product>/Results/toy-gate/<world>/`` and written under ``<product>/Results/comparison/``.

Rows: persistence, LightGBM, DLinear, simple MLP, aggregate physics, aggregate hybrid, grouped physics, grouped hybrid and the
true-parameter arm. Columns: NRMSE at 1 h and at 24 h (pooled and per regime where the record has it), the number of trainable
or identified parameters, and the identification error against the known value. Two blocks: T0a (clean) and T0b (planted).

Every number comes from a record. An absent record, arm or field is the explicit text ``not run``, never a number; what a record
does not hold by design is ``n/a`` (with its reason). Sources:

- black boxes and grouped physics, 1 h and 24 h: E1 (``e1``, one-step) and E2 (``e2``, day-ahead), `scores[arm]`;
- grouped hybrid: the comparison run ``e7c`` (E7 with the comparison arms), else the declared-run ``e7`` record; the hybrid and the
  physics read exogenous inputs only, so their windows are the same at 1 h and at 24 h and one record serves both horizons;
- aggregate physics, aggregate hybrid, true-parameter arm, the summed-series NRMSE, the parameter counts and the tau readings:
  the ``comparison`` block of ``e7c`` (see `comparison_arms`).

An aggregate arm forecasts the summed series only, so its pooled cell is its NRMSE on the summed series (marked) and it has no
regime cells.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

WORLDS = ("T0a", "T0b")
NOT_RUN = "not run"
NOT_RECORDED = "not recorded in the run records"
NOT_SCORED = "not scored on the summed series"
NA_ONE_GROUP = "n/a, one group"
NA_BLACKBOX = "n/a, no physical parameters"
HORIZONS = (("1h", "e1"), ("24h", "e2"))
CELLS = ("pooled", "scheduled", "always_conditioned")
GROUPS = ("S", "A", "C", "L")
ARMS = (
    ("persistence", "Persistence"), ("lightgbm", "LightGBM"), ("dlinear", "DLinear"), ("mlp_data_only_simple", "Simple MLP"),
    ("aggregate_physics", "Aggregate physics"), ("aggregate_hybrid", "Aggregate hybrid"), ("grouped_physics", "Grouped physics"),
    ("grouped_hybrid", "Grouped hybrid"), ("true_parameter", "True-parameter arm"),
)
BLACK_BOXES = ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple")
SCORE_KEY = {"persistence": "persistence", "lightgbm": "lightgbm", "dlinear": "dlinear", "mlp_data_only_simple": "mlp_data_only_simple", "grouped_physics": "physics"}
SUMMED_KEY = {"aggregate_physics": "physics_aggregate", "aggregate_hybrid": "hybrid_aggregate", "grouped_physics": "physics_grouped",
              "grouped_hybrid": "hybrid_grouped", "true_parameter": "true_parameter"}
NOTES = (
    "Black boxes carry no physical parameters: the identification column is not applicable to them, which the proposal declares as an advantage of the proposal.",
    "Black boxes use past consumption at 1 h (the previous hour is known), which is an advantage of the black boxes; the physics arms, the hybrids and the true-parameter arm read exogenous inputs only.",
    "The toy favours the method because it shares the generator family: the data are simulated by the 5R1C balance the physics arms fit.",
    "Horizons: 1 h is E1 (every hour of the 24 h window forecast one step ahead) and 24 h is E2 (day ahead). Physics, hybrid and true-parameter arms read exogenous inputs only, so their 24 h windows are the same at both horizons.",
    "Same seeds and same test origins for every row of a world; NRMSE is the mean over draws of the NRMSE of each draw (pooled over the four groups; per regime: scheduled = A and C, always conditioned = S and L).",
    "Aggregate arms forecast the summed series, so their pooled cell is the NRMSE on the summed series (marked) and they have no regime cells; the summed-series column scores every arm of the comparison run with one definition (the grouped arms summed over the four groups, the same origins).",
    "Identification of the grouped arms: relative error of tau in S and L (the H3a groups); A and C are shown as a diagnostic without threshold (the fitted emitter is a single-pole filter there). The grouped hybrid shares the frozen physics fit of the grouped physics arm, so its tau is the same reading.",
    "Identification of the aggregate arms: tau of the aggregate fit against the energy-weighted mean of the true taus, with weights equal to the mean hourly energy of each group in the training block; a declared convention and a diagnostic, not a threshold.",
    "True-parameter arm: oracle, toy only; the 5R1C balance with the true generating parameters, not fitted, descriptive upper bound without a hypothesis; identified parameters 0 and tau error 0 by construction.",
    "Parameter counts are the records' own (the PARAMETER_ORDER length for the physics, the network sizes for the MLP and the corrector); a count a record does not hold is marked as such.",
)


# --------------------------------------------------------------------------------------------------------------------
# Reading the records
# --------------------------------------------------------------------------------------------------------------------

def load_records(base):
    """{world: {experiment: record}} from ``<base>/<world>/<experiment>.json``; run stamps and absent files are skipped."""
    base = Path(base)
    out = {}
    for world in WORLDS:
        out[world] = {}
        folder = base / world
        if folder.is_dir():
            for path in sorted(folder.glob("*.json")):
                if not path.stem.startswith("run-scale"):
                    out[world][path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _get(record, *path):
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def _number(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf") else None


def _score_cells(score):
    """pooled, scheduled and always-conditioned cells of a `scores[arm]` entry, NOT_RUN where the field is absent."""
    if not isinstance(score, dict):
        return {c: NOT_RUN for c in CELLS}
    values = {"pooled": _get(score, "pooled"), "scheduled": _get(score, "regime", "scheduled"), "always_conditioned": _get(score, "regime", "always_conditioned")}
    return {c: (_number(v) if _number(v) is not None else NOT_RUN) for c, v in values.items()}


def _percent(x):
    return f"{100 * x:.1f} %"


# --------------------------------------------------------------------------------------------------------------------
# One row
# --------------------------------------------------------------------------------------------------------------------

def _nrmse(key, recs):
    """({horizon: cells}, source, pooled_is_summed) of one arm."""
    block = _get(recs.get("e7c"), "comparison")
    if key in BLACK_BOXES or key == "grouped_physics":
        cells = {h: _score_cells(_get(recs.get(exp), "scores", SCORE_KEY[key])) for h, exp in HORIZONS}
        return cells, "e1 (1 h), e2 (24 h)", False
    if key == "grouped_hybrid":
        for source in ("e7c", "e7"):
            score = _get(recs.get(source), "scores", "hybrid")
            if score is not None:
                return {h: _score_cells(score) for h, _ in HORIZONS}, source, False
        return {h: _score_cells(None) for h, _ in HORIZONS}, None, False
    if key == "true_parameter":
        cells = _score_cells(_get(block, "true_parameter", "scores"))
        return {h: dict(cells) for h, _ in HORIZONS}, "e7c" if block else None, False
    value = _number(_get(block, "nrmse_summed", SUMMED_KEY[key]))  # an aggregate arm: the summed series, one group
    cell = {"pooled": NOT_RUN if value is None else value, "scheduled": NOT_RUN if value is None else NA_ONE_GROUP,
            "always_conditioned": NOT_RUN if value is None else NA_ONE_GROUP}
    return {h: dict(cell) for h, _ in HORIZONS}, "e7c" if block else None, True


def _summed(key, recs):
    if key in BLACK_BOXES:
        return NOT_SCORED
    value = _number(_get(recs.get("e7c"), "comparison", "nrmse_summed", SUMMED_KEY[key]))
    return NOT_RUN if value is None else value


def _parameters(key, recs):
    counts = _get(recs.get("e7c"), "comparison", "parameter_counts")
    identified_each = _number(_get(counts, "physics_identified_per_group"))
    trainable_each = _number(_get(counts, "corrector_trainable_per_group"))
    groups = _number(_get(counts, "groups"))
    empty = {"identified": None, "trainable": None, "text": NOT_RUN}
    if key in ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple"):
        present = [_get(recs.get(exp), "scores", SCORE_KEY[key]) is not None for _, exp in HORIZONS]
        if not any(present):
            return empty
        if key == "persistence":
            return {"identified": 0, "trainable": 0, "text": "0"}
        if key != "mlp_data_only_simple":
            return {"identified": None, "trainable": None, "text": NOT_RECORDED}
        each = {}
        for h, exp in HORIZONS:
            per_group = _get(recs.get(exp), "parameter_counts", "mlp_data_only_simple")
            each[h] = next(iter(per_group.values())) if isinstance(per_group, dict) and per_group else None
            n_groups = len(per_group) if isinstance(per_group, dict) and per_group else None
        text = f"{each['1h'] if each['1h'] is not None else NOT_RUN} per group at 1 h, {each['24h'] if each['24h'] is not None else NOT_RUN} at 24 h (x {len(GROUPS) if n_groups is None else n_groups} groups)"
        return {"identified": 0, "trainable": None, "text": text}
    if key == "grouped_physics":
        each = _number(_get(recs.get("e1"), "parameter_counts", "physics_identified")) or _number(_get(recs.get("e2"), "parameter_counts", "physics_identified")) or identified_each
        if each is None:
            return empty
        total = int(each * (groups or len(GROUPS)))
        return {"identified": total, "trainable": 0, "text": f"{total} identified ({int(each)} per group x {int(groups or len(GROUPS))})"}
    if identified_each is None:
        return empty
    n_groups = int(groups or len(GROUPS))
    if key == "aggregate_physics":
        return {"identified": int(identified_each), "trainable": 0, "text": f"{int(identified_each)} identified (one group)"}
    if trainable_each is None:
        return empty
    if key == "aggregate_hybrid":
        return {"identified": int(identified_each), "trainable": int(trainable_each),
                "text": f"{int(identified_each)} identified + {int(trainable_each)} trainable (corrector, one group)"}
    if key == "grouped_hybrid":
        return {"identified": int(identified_each * n_groups), "trainable": int(trainable_each * n_groups),
                "text": f"{int(identified_each * n_groups)} identified + {int(trainable_each * n_groups)} trainable (corrector {int(trainable_each)} per group x {n_groups})"}
    return {"identified": 0, "trainable": 0, "text": "0 identified, 0 trainable"}  # the true-parameter arm


def _identification(key, recs):
    block = _get(recs.get("e7c"), "comparison")
    empty = {"text": NOT_RUN, "tau_error": None, "diagnostic": None, "aggregate_diagnostic": None}
    if key in BLACK_BOXES:
        return {**empty, "text": NA_BLACKBOX}
    if key in ("grouped_physics", "grouped_hybrid"):
        errors = {g: _number(_get(block, "tau", "grouped", g, "relative_error")) for g in GROUPS}
        if any(v is None for v in errors.values()):
            return empty
        return {"text": f"tau S {_percent(errors['S'])}, L {_percent(errors['L'])}; A {_percent(errors['A'])} and C {_percent(errors['C'])} (diagnostic)",
                "tau_error": {"S": errors["S"], "L": errors["L"]}, "diagnostic": {"A": errors["A"], "C": errors["C"]}, "aggregate_diagnostic": None}
    if key in ("aggregate_physics", "aggregate_hybrid"):
        error = _number(_get(block, "tau", "aggregate", "relative_error"))
        if error is None:
            return empty
        return {"text": f"aggregate tau against the energy-weighted mean of the true taus: {_percent(error)} (diagnostic)",
                "tau_error": None, "diagnostic": None, "aggregate_diagnostic": error}
    errors = {g: _number(_get(block, "true_parameter", "tau_relative_error", g)) for g in ("S", "L")}
    if any(v is None for v in errors.values()):
        return empty
    return {"text": "tau error 0 % by construction (identified parameters: 0)" if all(v == 0 for v in errors.values())
            else f"tau S {_percent(errors['S'])}, L {_percent(errors['L'])} (expected 0 by construction)",
            "tau_error": errors, "diagnostic": None, "aggregate_diagnostic": None}


def build_row(key, name, recs):
    nrmse, source, summed_pooled = _nrmse(key, recs)
    return {"key": key, "arm": name, "nrmse": nrmse, "pooled_is_summed_series": summed_pooled, "summed": _summed(key, recs),
            "params": _parameters(key, recs), "identification": _identification(key, recs), "sources": {"nrmse": source}}


def build_table(records):
    """{"worlds": {world: [row]}, "notes": [...]} from {world: {experiment: record}}; a world or record not given is not run."""
    return {"worlds": {w: [build_row(key, name, records.get(w) or {}) for key, name in ARMS] for w in WORLDS}, "notes": list(NOTES)}


# --------------------------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------------------------

def _fmt(x, mark=""):
    return f"{x:.2f}{mark}" if isinstance(x, (int, float)) else str(x)


def render_markdown(table):
    lines = ["# Comparison table of the toy", "",
             "One table, two worlds: T0a (clean) and T0b (planted residual and spectral band). Every cell comes from a run record; `not run` marks an absent record.", ""]
    head = ["Arm", "NRMSE 1 h pooled", "NRMSE 1 h scheduled", "NRMSE 1 h always conditioned", "NRMSE 24 h pooled", "NRMSE 24 h scheduled",
            "NRMSE 24 h always conditioned", "NRMSE summed series", "Trainable or identified parameters", "Identification against the known value"]
    for world, rows in table["worlds"].items():
        lines += [f"## {world}", "", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        for r in rows:
            mark = " (summed series)" if r["pooled_is_summed_series"] else ""
            cells = [_fmt(r["nrmse"]["1h"]["pooled"], mark), _fmt(r["nrmse"]["1h"]["scheduled"]), _fmt(r["nrmse"]["1h"]["always_conditioned"]),
                     _fmt(r["nrmse"]["24h"]["pooled"], mark), _fmt(r["nrmse"]["24h"]["scheduled"]), _fmt(r["nrmse"]["24h"]["always_conditioned"]),
                     _fmt(r["summed"]), r["params"]["text"], r["identification"]["text"]]
            lines.append("| " + " | ".join([r["arm"], *cells]) + " |")
        lines.append("")
    lines += ["## Notes", "", *[f"- {note}" for note in table["notes"]], ""]
    return "\n".join(lines)


CSV_COLUMNS = ("world", "arm", "nrmse_1h_pooled", "nrmse_1h_scheduled", "nrmse_1h_always_conditioned", "nrmse_24h_pooled", "nrmse_24h_scheduled",
               "nrmse_24h_always_conditioned", "pooled_is_summed_series", "nrmse_summed_series", "parameters", "identified_parameters", "trainable_parameters",
               "tau_error_S", "tau_error_L", "tau_error_A_diagnostic", "tau_error_C_diagnostic", "tau_error_aggregate_diagnostic", "identification", "source")


def render_csv(table):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for world, rows in table["worlds"].items():
        for r in rows:
            ident = r["identification"]
            na = ident["text"] if ident["tau_error"] is None and ident["aggregate_diagnostic"] is None else ""
            tau = ident["tau_error"] or {}
            diag = ident["diagnostic"] or {}
            line = {"world": world, "arm": r["arm"], "pooled_is_summed_series": r["pooled_is_summed_series"], "nrmse_summed_series": r["summed"],
                    "parameters": r["params"]["text"], "identified_parameters": "" if r["params"]["identified"] is None else r["params"]["identified"],
                    "trainable_parameters": "" if r["params"]["trainable"] is None else r["params"]["trainable"],
                    "tau_error_S": tau.get("S", na), "tau_error_L": tau.get("L", na), "tau_error_A_diagnostic": diag.get("A", na), "tau_error_C_diagnostic": diag.get("C", na),
                    "tau_error_aggregate_diagnostic": na if ident["aggregate_diagnostic"] is None else ident["aggregate_diagnostic"],
                    "identification": ident["text"], "source": r["sources"]["nrmse"] or NOT_RUN}
            for horizon in ("1h", "24h"):
                for cell in CELLS:
                    line[f"nrmse_{horizon}_{cell}"] = r["nrmse"][horizon][cell]
            writer.writerow(line)
    return out.getvalue()


def write_table(product="pi5rc", out_dir=None):
    """Read ``<product>/Results/toy-gate`` and write ``comparison-table.md`` and ``comparison-table.csv`` under
    ``<product>/Results/comparison`` (or `out_dir`). Returns the two paths."""
    product = Path(product)
    table = build_table(load_records(product / "Results" / "toy-gate"))
    folder = Path(out_dir) if out_dir else product / "Results" / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    md, csv_path = folder / "comparison-table.md", folder / "comparison-table.csv"
    md.write_text(render_markdown(table), encoding="utf-8")
    csv_path.write_text(render_csv(table), encoding="utf-8")
    return [md, csv_path]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for path in write_table(argv[0] if argv else "pi5rc"):
        print(path)


if __name__ == "__main__":
    main()
