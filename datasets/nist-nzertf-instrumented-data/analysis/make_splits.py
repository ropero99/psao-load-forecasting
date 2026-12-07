"""Regenerate splits.json of the NZERTF official preparation (version 1) from the two hourly CSVs and check every count.
usage: python3 -I make_splits.py <dataset_dir>     (stdlib only; reads extracted/nzertf-{Y1,Y2}-hourly.csv; writes <dataset_dir>/splits.json)
Rule (operator, 2026-11-20): each year is its own case; first 8760 rows (Y1 drops the closing stamp 2014-07-01 00:00);
train 6456 h (269 d), validation next 768 h (32 d), test last 1536 h (64 d). Years are never mixed.
Row indices are 0-based data rows of each CSV (header excluded), inclusive. Timestamps are local with the published UTC offset."""
import csv, hashlib, json, sys, datetime as dt
d = sys.argv[1]
MASKS = ["gap_flag", "declared_gap", "neg_power_flag", "sentinel_flag"]
SIZES = [("train", 6456), ("validation", 768), ("test", 1536)]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def isna(s): return s in ("", "NA")
def stats(R):
    out = {"rows": len(R), "masks": {}}
    for m in MASKS:
        f = sum(int(r[m]) for r in R); out["masks"][m] = {"flagged": f, "usable": len(R) - f}
    out["NA_outdoor_temp_C"] = sum(isna(r["outdoor_temp_C"]) for r in R)
    out["NA_hp_total_W"] = sum(isna(r["hp_total_W"]) for r in R)
    ok = [r for r in R if all(r[m] == "0" for m in MASKS)]
    out["usable_all_masks_clear"] = len(ok)
    out["usable_not_NA_not_sentinel_not_negative"] = sum(1 for r in R if r["gap_flag"] == "0" and r["neg_power_flag"] == "0" and r["sentinel_flag"] == "0")
    return out
files, cases = [], {}
for y, tag in (("Y1", "Y1"), ("Y2", "Y2")):
    p = f"{d}/extracted/nzertf-{y}-hourly.csv"; rows = list(csv.DictReader(open(p, newline="")))
    files.append({"path": f"datasets/nist-nzertf-instrumented-data/extracted/nzertf-{y}-hourly.csv", "year": y, "sha256": sha(p), "rows": len(rows)})
    dropped = None
    if y == "Y1":
        assert len(rows) == 8761 and rows[-1]["timestamp_local"].startswith("2014-07-01 00:00:00"), "Y1 closing stamp"
        dropped = {"row": 8760, "timestamp": rows[-1]["timestamp_local"], "reason": "closing stamp of the source, dropped by the operator's rule so that the year has 8760 rows (the CSV is not modified)"}
        rows = rows[:8760]
    assert len(rows) == 8760 == sum(n for _, n in SIZES)
    utc = [dt.datetime.fromisoformat(r["timestamp_local"]).astimezone(dt.timezone.utc) for r in rows]
    assert all(int((b - a).total_seconds()) == 3600 for a, b in zip(utc, utc[1:])), "UTC step"
    blocks, i = {}, 0
    for name, n in SIZES:
        R = rows[i:i + n]
        blocks[name] = {"start": R[0]["timestamp_local"], "end": R[-1]["timestamp_local"], "start_utc": utc[i].isoformat(), "end_utc": utc[i + n - 1].isoformat(),
                        "row_first": i, "row_last": i + n - 1, "days_of_24h": n // 24, **stats(R)}
        assert n % 24 == 0
        i += n
    assert i == 8760
    cases[y] = {"file": files[-1]["path"], "rule": "chronological, whole 24-h units: train 6456 h (269 d), validation 768 h (32 d), test 1536 h (64 d)", "blocks": blocks,
                "dropped": dropped, "total_rows_in_blocks": 8760,
                "block_edges_on_local_midnight": {k: b["start"][11:16] == "00:00" for k, b in blocks.items()}}
out = {"slug": "nist-nzertf-instrumented-data", "version": 1, "decided": "2026-11-20", "decided_by": "operator", "files": files,
       "timezone": "local time with the published UTC offset (-04:00 / -05:00, DST observed); block sizes are counted in rows = hours of UTC elapsed time",
       "row_index": "0-based data rows of the CSV, header excluded, bounds inclusive",
       "method": "chronological blocks train, validation, test per year; the two years are separate cases and never pooled; masks stay columns, no row is deleted",
       "derivation": "the proportions of the Campus preparation (4824/576/1152 over 6552 h, 73.6/8.8/17.6 per cent) rounded to whole days of 8760 h",
       "cases": cases}
json.dump(out, open(f"{d}/splits.json", "w"), indent=1)
for y, c in cases.items():
    for k, b in c["blocks"].items(): print(y, k, b["start"], b["end"], b["row_first"], b["row_last"], b["rows"], {m: v["flagged"] for m, v in b["masks"].items()}, "NA_out", b["NA_outdoor_temp_C"], "NA_hp", b["NA_hp_total_W"], "clear", b["usable_all_masks_clear"], "noNA/neg/sent", b["usable_not_NA_not_sentinel_not_negative"])
    print(y, "local-midnight starts:", c["block_edges_on_local_midnight"], "dropped:", c["dropped"] and c["dropped"]["timestamp"])
print("all counts checked")
