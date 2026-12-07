"""Regenerate splits.json of the Annex 71 official preparation (version 1) from the two hourly CSVs and check every count.
usage: python3 -I make_splits.py <dataset_dir>     (stdlib only; reads extracted/annex71-{N2,O5}-hourly.csv; writes <dataset_dir>/splits.json)
Rule (operator, 2026-11-20): N2 by experiment phase; O5 extended segment only, 60/15/25 per cent by rows. See PREPARATION.md.
Row indices are 0-based data rows of each CSV (header excluded), inclusive. Timestamps are naive CET (UTC+1, no DST)."""
import csv, hashlib, json, sys
d = sys.argv[1]
MASKS = ["excl_o5_simulated", "excl_prbs", "excl_blind_na", "excl_missing_26h", "excl_any", "o5_scope_flag"]
USER3_VAL_ROWS = 204  # first 25 per cent of 816
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def load(h):
    p = f"{d}/extracted/annex71-{h}-hourly.csv"
    return p, list(csv.DictReader(open(p, newline="")))
def num(s): return None if s in ("", "NA", "nan") else float(s)
def stats(rows, idx):
    R = [rows[i] for i in idx]
    tair = [c for c in R[0] if c.startswith("Tair_")] if R else []
    out = {"rows": len(R), "masks": {}}
    for m in MASKS:
        f = sum(int(r[m]) for r in R); out["masks"][m] = {"flagged": f, "usable": len(R) - f}
    ok = [r for r in R if r["excl_any"] == "0"]
    out["usable_after_excl_any"] = len(ok)
    out["usable_after_excl_any_with_heat_and_Tair_non_NA"] = sum(1 for r in ok if num(r["heat_total_W"]) is not None and all(num(r[c]) is not None for c in tair))
    out["usable_after_excl_any_with_heat_gt_0"] = sum(1 for r in ok if (num(r["heat_total_W"]) or 0) > 0)
    out["heat_total_W_NA_rows"] = sum(1 for r in R if num(r["heat_total_W"]) is None)
    out["by_phase"] = {}
    for r in R: out["by_phase"][r["phase"]] = out["by_phase"].get(r["phase"], 0) + 1
    return out
def block(rows, idx):
    assert idx == list(range(idx[0], idx[-1] + 1)), "block is not contiguous"
    return {"start": rows[idx[0]]["timestamp_cet"][:16], "end": rows[idx[-1]]["timestamp_cet"][:16], "row_first": idx[0], "row_last": idx[-1], **stats(rows, idx)}
files, cases = [], {}
for h in ("N2", "O5"):
    p, rows = load(h); files.append({"path": f"datasets/iea-annex71-twin-houses-holzkirchen/extracted/annex71-{h}-hourly.csv", "house": h, "sha256": sha(p), "rows": len(rows)})
    assert len(rows) == 4229
    ph = lambda names, seg=None: [i for i, r in enumerate(rows) if r["phase"] in names and (seg is None or r["segment"] == seg)]
    n = {k: len(ph([k])) for k in ("coheating", "user1", "user2", "reinit", "user3", "free_prbs", "free_float", "tracer_gas")}
    assert n == {"coheating": 279, "user1": 1057, "user2": 662, "reinit": 88, "user3": 816, "free_prbs": 756, "free_float": 537, "tracer_gas": 34}, n
    ext = [i for i, r in enumerate(rows) if r["segment"] == "extended"]
    unused_ext = ph(["free_prbs", "free_float", "tracer_gas"])
    if h == "N2":
        tr = [i for i, r in enumerate(rows) if r["segment"] == "main"]  # coheating + user1 + user2, 1998 rows; coheating rows are masked, never deleted
        reinit, u3 = ph(["reinit"]), ph(["user3"])
        va = reinit + u3[:USER3_VAL_ROWS]; te = u3[USER3_VAL_ROWS:]
        unused = [{"rows": unused_ext, "reason": "unused: no heating or PRBS excluded (free_prbs, free_float, tracer_gas phases)"}]
        rule = "by experiment phases, chronological"
        assert (len(tr), len(va), len(te), len(unused_ext)) == (1998, 292, 612, 1327)
    else:
        seg = ph(["reinit", "user3"]); assert len(seg) == 904
        a, b = round(904 * 0.60), round(904 * 0.15)   # 542, 136 (542.4 and 135.6 rounded); test = remainder 226 = 25 per cent
        tr, va, te = seg[:a], seg[a:a + b], seg[a + b:]
        unused = [{"rows": [i for i, r in enumerate(rows) if r["segment"] == "main"], "reason": "unused: main experiment out of scope for O5 (o5_scope_flag; coheating masked by excl_blind_na)"},
                  {"rows": unused_ext, "reason": "unused: no heating or PRBS excluded (free_prbs, free_float, tracer_gas phases)"}]
        rule = "extended segment only (reinit + user3), chronological 60/15/25 per cent by rows (documented fallback)"
        assert (len(tr), len(va), len(te)) == (542, 136, 226)
    allidx = tr + va + te + [i for u in unused for i in u["rows"]]
    assert sorted(allidx) == list(range(4229)), "every row in exactly one place"
    assert tr[-1] < va[0] and va[-1] < te[0], "blocks are chronological"
    cases[h] = {"file": files[-1]["path"], "rule": rule, "blocks": {"train": block(rows, tr), "validation": block(rows, va), "test": block(rows, te)},
                "unused": [{"reason": u["reason"], "rows": len(u["rows"]), "row_ranges": [[u["rows"][0], u["rows"][-1]]] if u["rows"] == list(range(u["rows"][0], u["rows"][-1] + 1)) else "see by_phase", **{k: v for k, v in stats(rows, u["rows"]).items() if k in ("by_phase",)}} for u in unused],
                "total_rows": 4229}
out = {"slug": "iea-annex71-twin-houses-holzkirchen", "version": 1, "decided": "2026-11-20", "decided_by": "operator",
       "files": files, "timezone": "naive CET (UTC+1, no DST), as the CSV timestamp_cet column",
       "row_index": "0-based data rows of the CSV, header excluded, bounds inclusive",
       "method": "chronological blocks train, validation, test per house; N2 by experiment phases of Table 17, O5 by row proportions inside the extended segment; masks stay columns, no row is deleted",
       "mask_note": "the coheating rows of the main segment are inside N2 train and are all masked by excl_blind_na (279 of 284 blind-NaN hours)",
       "phase_edges_checked_against": "Table 17 of 01_Experimental specification BESmodVAL_annex71_final_v1_0.pdf (End row), 2026-11-20: no edge differs",
       "cases": cases}
json.dump(out, open(f"{d}/splits.json", "w"), indent=1)
for h, c in cases.items():
    for k, b in c["blocks"].items(): print(h, k, b["start"], b["end"], b["row_first"], b["row_last"], b["rows"], "usable", b["usable_after_excl_any"], "complete", b["usable_after_excl_any_with_heat_and_Tair_non_NA"], "heat>0", b["usable_after_excl_any_with_heat_gt_0"])
    for u in c["unused"]: print(h, "unused", u["rows"], u["reason"])
print("all counts checked")
