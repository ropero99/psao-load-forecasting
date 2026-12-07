"""Build the hourly Annex 71 tables (one CSV per house, main + extended stacked).
usage: uv run --with pandas --with openpyxl python -I build_hourly.py <dataset_dir>
Source: OPEN full1 60-min files (power, Tair 110 cm, Tset), weather 60-min compensated
(AmbientAirTemperature), BLIND 60-min main files (only to locate the 284 NaN hours).
Timestamps naive CET (UTC+1, no DST) as the spec states. NA kept as NA."""
import sys, json, pandas as pd, numpy as np
d = sys.argv[1]
E_ = f"{d}/extracted/x71ext/04_Data_Extended_Experiment"; M_ = f"{d}/extracted/x71main/03_Data_Main_Experiment"
ROOMS10 = ["bath","bed","child1","child2","corridor","dining","doorway","kitchen","living","stairs"]
TSET7 = ["bath","bed","child1","child2","dining","kitchen","living"]
# Table 17 phase edges of the experimental specification (local CET). A row stamped t belongs to the phase with start < t <= end.
PH = [("2018-12-07 18:00","2018-12-19 09:00","coheating"),("2018-12-19 09:00","2019-02-01 10:30","user1"),("2019-02-01 10:30","2019-03-01 00:00","user2"),
      ("2019-03-18 00:00","2019-03-22 10:30","reinit"),("2019-03-22 10:30","2019-04-25 10:30","user3"),("2019-04-25 10:30","2019-05-26 22:20","free_prbs"),
      ("2019-05-26 22:20","2019-06-18 07:00","free_float"),("2019-06-18 07:00","2019-06-19 17:00","tracer_gas")]
def phase(t):
    for a,b,n in PH:
        if pd.Timestamp(a) < t <= pd.Timestamp(b): return n
    return "NA"
def load(house, seg):
    h = house.lower()
    if seg == "main":
        f = f"{M_}/Experiment1 - open/Twin_house_{house}_exp1_full1_60min.xlsx"; fb = f"{M_}/Experiment1 - blind/Twin_house_{house}_exp1_60min.xlsx"; fw = f"{M_}/Weather Data/Twin_house_weather_exp1_60min_compensated.xlsx"
    else:
        f = f"{E_}/Experiment2 - open/Twin_house_{house}_exp2_full1_60min.xlsx"; fb = f"{E_}/Experiment2 - blind/Twin_house_{house}_exp2_60min.xlsx"; fw = f"{E_}/Weather Data/Twin_house_weather_exp2_60min_compensated.xlsm"
    o = pd.read_excel(f); w = pd.read_excel(fw); b = pd.read_excel(fb)
    for x in (o, b, w): x.rename(columns={x.columns[1]: "DATE"}, inplace=True)  # the extended files name it as.character(index(dat..)); it is always column 2
    assert o["DATE"].is_unique and (o["DATE"].values == w["DATE"].values).all(), (house, seg, "open/weather timestamps differ")
    out = pd.DataFrame({"timestamp_cet": o["DATE"]})
    out["segment"] = seg; out["phase"] = [phase(t) for t in out.timestamp_cet]
    out["outdoor_temp_C"] = w["AmbientAirTemperature"].values
    P = o[[f"{h}_aroom_{r}_heat_elP" for r in ROOMS10]]
    out["heat_total_W"] = P.sum(axis=1, min_count=10).values
    out["heat_dining_W"] = o[f"{h}_aroom_dining_heat_elP"].values
    for r in ROOMS10: out[f"Tair_{r}_C"] = o[f"{h}_aroom_{r}_110_AT"].values
    for r in TSET7: out[f"Tset_{r}_C"] = o[f"Tset_{r}"].values
    # masks
    t = out.timestamp_cet
    out["excl_o5_simulated"] = ((house == "O5") & (t >= "2018-12-24 07:00") & (t <= "2018-12-25 11:00")).astype(int)
    out["excl_prbs"] = ((out.phase == "free_prbs")).astype(int)
    bl = b[["DATE"] + [f"{h}_aroom_{r}_heat_elP" for r in ROOMS10 if f"{h}_aroom_{r}_heat_elP" in b.columns]].copy()
    bn = set(bl.loc[bl.drop(columns="DATE").isna().any(axis=1), "DATE"]) if seg == "main" else set()
    out["excl_blind_na"] = [int(x in bn) for x in t]
    out["excl_missing_26h"] = ((seg == "extended") & (t >= "2019-06-18 16:00") & (t <= "2019-06-19 17:00")).astype(int)
    out["excl_any"] = out[["excl_o5_simulated","excl_prbs","excl_blind_na","excl_missing_26h"]].max(axis=1)
    out["o5_scope_flag"] = int(house == "O5") * ((seg == "main") & (out.phase != "coheating")).astype(int)
    return out
rep = {}
for house in ("N2", "O5"):
    df = pd.concat([load(house, "main"), load(house, "extended")], ignore_index=True)
    p = f"{d}/extracted/annex71-{house}-hourly.csv"
    df.to_csv(p, index=False, na_rep="NA", date_format="%Y-%m-%d %H:%M:%S")
    r = {"file": p, "rows": len(df), "rows_by_segment": df.segment.value_counts().to_dict(),
         "first": str(df.timestamp_cet.iloc[0]), "last": str(df.timestamp_cet.iloc[-1]), "columns": len(df.columns),
         "NA_heat_total": int(df.heat_total_W.isna().sum()), "NA_outdoor": int(df.outdoor_temp_C.isna().sum()),
         "NA_Tair_any": int(df[[c for c in df if c.startswith('Tair_')]].isna().any(axis=1).sum()), "NA_Tset_any": int(df[[c for c in df if c.startswith('Tset_')]].isna().any(axis=1).sum()),
         "phase_rows": df.phase.value_counts().to_dict(),
         "excl": {c: int(df[c].sum()) for c in ["excl_o5_simulated","excl_prbs","excl_blind_na","excl_missing_26h","excl_any","o5_scope_flag"]},
         "heat_total_gt0_rows": int((df.heat_total_W > 0).sum()),
         "heat_gt0_not_excluded": int(((df.heat_total_W > 0) & (df.excl_any == 0)).sum()),
         "heat_gt0_main": int(((df.heat_total_W > 0) & (df.segment == "main")).sum()),
         "heat_gt0_ext": int(((df.heat_total_W > 0) & (df.segment == "extended")).sum()),
         "heat_gt0_ext_not_prbs": int(((df.heat_total_W > 0) & (df.segment == "extended") & (df.excl_prbs == 0)).sum()),
         "gap_between_segments_days": str(df.timestamp_cet[df.segment == "extended"].iloc[0] - df.timestamp_cet[df.segment == "main"].iloc[-1])}
    steps = df.groupby("segment").timestamp_cet.apply(lambda s: s.diff().dropna().value_counts().to_dict())
    r["step_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in steps.items()} if hasattr(steps, "items") else str(steps)
    rep[house] = r
json.dump(rep, open(f"{d}/analysis/build_hourly.out.json", "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
