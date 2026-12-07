"""Build the hourly NZERTF tables per year from raw/<year>/{HVAC,OutEnv}-hour.csv.
usage: python3 -I build_hourly.py <dataset_dir>
Columns: timestamp_local (as published, with UTC offset), utc_offset, outdoor_temp_C,
hp_outdoor_W, hp_indoor_W, hp_total_W (= indoor + outdoor; NA if either NA),
gap_flag (1 when any of the three source values is NA), declared_gap (1 inside the v12 declared windows; edges are a GUESS: Y1 2013-08-02 00:00..2013-08-06 23:00, Y2 2015-05-30 00:00..2015-05-31 23:00 (48 h) and 2015-10-20 00:00..2015-10-22 23:00 (72 h)), neg_power_flag (1 when hp_indoor_W or hp_outdoor_W < 0, kept not deleted), sentinel_flag (1 when any of the three values has |x| > 1e6, a logger overflow value kept not deleted), setpoint_heat_C, setpoint_cool_C (constants).
NA kept as NA (empty cell)."""
import csv, sys, json, datetime as dt
d = sys.argv[1]
out = {}
for year, folder in (("Y1", "2014"), ("Y2", "2015")):
    def rd(f):
        r = list(csv.DictReader(open(f"{d}/raw/{folder}/{f}-hour.csv", newline="")))
        return {x["Timestamp"]: x for x in r}, [x["Timestamp"] for x in r]
    H, hk = rd("HVAC"); O, ok = rd("OutEnv")
    assert hk == ok, "timestamps differ"
    def num(s):
        s = (s or "").strip()
        return None if s == "" or s.lower() == "nan" else float(s)
    rows = []
    for ts in hk:
        t = num(O[ts]["OutEnv_OutdoorAmbTemp"]); o = num(H[ts]["HVAC_HeatPumpOutdoorUnitPower"]); i = num(H[ts]["HVAC_HeatPumpIndoorUnitPower"])
        tot = None if (o is None or i is None) else o + i
        loc = ts[:16]
        win = {"Y1": [("2013-08-02 00:00", "2013-08-06 23:00")], "Y2": [("2015-05-30 00:00", "2015-05-31 23:00"), ("2015-10-20 00:00", "2015-10-22 23:00")]}[year]
        dg = int(any(a <= loc <= b for a, b in win))
        neg = int((o is not None and o < 0) or (i is not None and i < 0))
        sen = int(any(v is not None and abs(v) > 1e6 for v in (t, o, i)))
        rows.append((ts, ts[-6:], t, o, i, tot, int(None in (t, o, i)), dg, neg, sen))
    f = lambda v: "NA" if v is None else repr(v)
    p = f"{d}/extracted/nzertf-{year}-hourly.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_local", "utc_offset", "outdoor_temp_C", "hp_outdoor_W", "hp_indoor_W", "hp_total_W", "gap_flag", "declared_gap", "neg_power_flag", "sentinel_flag", "setpoint_heat_C", "setpoint_cool_C"])
        for r in rows:
            w.writerow([r[0], r[1], f(r[2]), f(r[3]), f(r[4]), f(r[5]), r[6], r[7], r[8], r[9], 21, 24])
    # gap runs (consecutive flagged rows) and timestamp continuity in UTC
    runs = []; cur = None
    for r in rows:
        if r[6]:
            cur = [r[0], r[0], 1] if cur is None else [cur[0], r[0], cur[2] + 1]
        elif cur: runs.append(cur); cur = None
    if cur: runs.append(cur)
    utc = [dt.datetime.fromisoformat(r[0]).astimezone(dt.timezone.utc) for r in rows]
    steps = {}
    for a, b in zip(utc, utc[1:]):
        k = int((b - a).total_seconds()); steps[k] = steps.get(k, 0) + 1
    out[year] = dict(file=p, rows=len(rows), first=rows[0][0], last=rows[-1][0],
        offsets={o: sum(1 for r in rows if r[1] == o) for o in sorted({r[1] for r in rows})},
        utc_step_seconds=steps, duplicate_ts=len(hk) - len(set(hk)),
        na={"outdoor_temp": sum(r[2] is None for r in rows), "hp_outdoor": sum(r[3] is None for r in rows), "hp_indoor": sum(r[4] is None for r in rows), "hp_total": sum(r[5] is None for r in rows)},
        gap_hours=sum(r[6] for r in rows), declared_gap_hours=sum(r[7] for r in rows), declared_gap_hours_with_NA=sum(r[7] and r[6] for r in rows), neg_power_hours=sum(r[8] for r in rows), sentinel_hours=sum(r[9] for r in rows), gap_runs=[dict(start=a, end=b, hours=n) for a, b, n in runs if n >= 1])
json.dump(out, open(f"{d}/analysis/build_hourly.out.json", "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "gap_runs"} | {"gap_runs_n": len(v["gap_runs"]), "gap_runs_ge6h": [g for g in v["gap_runs"] if g["hours"] >= 6]} for k, v in out.items()}, indent=1))
