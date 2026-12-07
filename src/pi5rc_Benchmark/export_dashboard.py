"""Export the records of a full run to the layout the command center's experiments panel reads, under a product
folder: `Results/summary.json`, `Results/significance_full.json` and `Results/tables/`. Only numbers the records hold
are written. It never writes a verdict of its own, `Results/discussion.json` or an approval file
(`Experimental_AGREED.md`): the discussion is written from the results and the approval is the operator's.

    python -m pi5rc_Benchmark.export_dashboard --source pi5rc/Results/full --product pi5rc_full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SIGNIFICANCE_KEYS = ("comparison", "test", "statistic", "p_value", "p_adjusted", "correction", "effect_size",
                     "effect_size_name", "ci_low", "ci_high", "n", "alpha")
ALPHA = 0.05
DM = "Diebold-Mariano with the Harvey-Leybourne-Newbold correction"
KWH2 = "mean loss differential (kWh^2 per origin), negative favours the left arm"


def _row(experiment, hypothesis, comparison, test, r, *, effect_name, correction="Holm", n=None):
    low, high = (r.get("interval") or [None, None])[:2]
    return {"comparison": comparison, "test": test, "statistic": r.get("statistic"), "p_value": r.get("p_value"),
            "p_adjusted": r.get("adjusted_p"), "correction": correction if r.get("adjusted_p") is not None else "none",
            "effect_size": r.get("mean_differential", r.get("difference", r.get("difference_pp"))), "effect_size_name": effect_name,
            "ci_low": low, "ci_high": high, "n": n if n is not None else r.get("origins"), "alpha": ALPHA,
            "hypothesis": hypothesis, "experiment": experiment}


def significance_rows(records):
    rows = []
    for name in ("e1", "e2"):
        rec = records.get(name) or {}
        hyp = "E1.a" if name == "e1" else "E2.a"
        for r in rec.get("regime_significance", []):
            rows.append(_row(name.upper(), hyp, f"{name.upper()} {r['left']} against {r['right']}, regime {r['regime']}", DM, r, effect_name=KWH2))
    for key, r in ((records.get("e3") or {}).get("contrasts") or {}).items():
        rows.append(_row("E3", key, f"E3 {key}", DM, r, effect_name=KWH2))
    e6 = records.get("e6") or {}
    if isinstance(e6.get("E6.a"), dict):
        rows.append(_row("E6", "E6.a", "E6 band error with eta against eta = 0", "paired moving-block bootstrap over 168 h blocks", e6["E6.a"], effect_name="band error difference (log units)"))
    if isinstance(e6.get("E6.b"), dict):
        rows.append(_row("E6", "E6.b", "E6 NRMSE with eta against eta = 0, non-inferiority", "Diebold-Mariano non-inferiority", e6["E6.b"], effect_name="NRMSE difference (pp)"))
    for group, per in ((records.get("e7") or {}).get("contrasts_by_group") or {}).items():
        for key, r in per.items():
            if isinstance(r, dict) and "p_value" in r:
                rows.append(_row("E7", key, f"E7 {key}, group {group}", DM, r, effect_name=KWH2))
    return rows


def summary(records):
    out = {}
    for name, rec in records.items():
        scores = rec.get("scores")
        if isinstance(scores, dict):
            out[name] = {arm: (v["pooled"] if isinstance(v, dict) and "pooled" in v else v) for arm, v in scores.items()}
        else:
            out[name] = {}
        for key in ("verdict", "verdicts", "h1", "h1_combined"):
            if key in rec:
                out[name][key] = rec[key]
    return out


def tables(records):
    files = {}
    lines = ["| Arm | NRMSE (pooled) |", "| --- | --- |"]
    for name in ("e1", "e2"):
        scores = (records.get(name) or {}).get("scores") or {}
        if scores:
            files[f"{name}_arms.md"] = "\n".join(lines + [f"| {arm} | {v['pooled']:.4g} |" for arm, v in scores.items() if isinstance(v, dict) and "pooled" in v]) + "\n"
    e0 = (records.get("e0") or {}).get("groups") or {}
    if e0:
        rows = ["| Group | NRMSE of the profile | NRMSE of the profile plus temperature | Difference | Gate verdict |", "| --- | --- | --- | --- | --- |"]
        for g, r in e0.items():
            rows.append(f"| {g} | {r.get('nrmse_profile', '')} | {r.get('nrmse_temperature', '')} | {r.get('difference_pp', '')} | {r.get('verdict', '')} |")
        files["e0_gate.md"] = "\n".join(rows) + "\n"
    return files


def export(source, product):
    source, product = Path(source), Path(product)
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(source.glob("e[0-9].json"))}
    results = product / "Results"
    (results / "tables").mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary(records), indent=1, sort_keys=True), encoding="utf-8")
    (results / "significance_full.json").write_text(json.dumps(significance_rows(records), indent=1), encoding="utf-8")
    for name, text in tables(records).items():
        (results / "tables" / name).write_text(text, encoding="utf-8")
    return {"experiments": sorted(records), "significance_rows": len(significance_rows(records))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="a Results/full* folder holding e0.json .. e8.json")
    parser.add_argument("--product", required=True, help="the product folder to write Results/ into")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.source, args.product)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
