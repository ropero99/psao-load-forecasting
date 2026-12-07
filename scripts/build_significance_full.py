"""Copy every recorded test of the declared full runs into Results/significance_full.json.

Values are copied as recorded; a field the record does not carry is left out.
Run from anywhere: python3 scripts/build_significance_full.py (paths are relative to this repository).
Field names follow the dashboard schema (p_adjusted, effect_size_name, ci_low/ci_high, alpha).
"""
import json
from pathlib import Path

PRODUCT = Path(__file__).resolve().parents[1] / "pi5rc"
R = PRODUCT / "Results"
rows = []


def load(rel):
    return json.loads((R / rel).read_text())


RENAME = {"adjusted_p": "p_adjusted", "effect_size_kind": "effect_size_name"}


def add(**row):
    out = {}
    for k, v in row.items():
        if v is None:
            continue
        if k == "interval" and isinstance(v, (list, tuple)) and len(v) == 2:
            out["ci_low"], out["ci_high"] = v
            continue
        out[RENAME.get(k, k)] = v
    out.setdefault("alpha", 0.05)
    rows.append(out)


DM = "Diebold-Mariano with the Harvey-Leybourne-Newbold correction (declared in the protocol)"

# E1 and E2: per regime, the Holm family of the record is the regime.
for exp, hyp, rel, mode in (("E1", "H2", "full-v17/e1.json", "one-step"),
                            ("E2", "H3", "full-v17/e2.json", "day-ahead")):
    rec = load(rel)
    for i, r in enumerate(rec["regime_significance"]):
        add(comparison=f"{exp}.a {mode} {r['regime']}: {r['left']} vs {r['right']}",
            hypothesis=hyp, experiment=exp, proposal_hypothesis="H1", contrast=f"{exp}.a",
            regime=r["regime"], left=r["left"], right=r["right"], test=DM,
            statistic=r["statistic"], p_value=r["p_value"], adjusted_p=r["adjusted_p"],
            correction=f"Holm within the {rec['holm_family']} family",
            effect_size=r["mean_differential"], effect_size_kind="mean loss differential (left minus right)",
            interval=r["interval"], interval_kind="block-bootstrap interval of the mean loss differential",
            n=r["origins"], n_kind="origins", confirmatory=True,
            source=f"Results/{rel}#/regime_significance/{i}")

# E3: confirmatory family of three, plus the diagnostic E3.b.
rec = load("full-v17/e3.json")
for name, c in rec["contrasts"].items():
    add(comparison=f"{name} pooled", hypothesis="H4", experiment="E3",
        proposal_hypothesis="H2a" if name == "E3.c" else "H1", contrast=name, test=DM,
        statistic=c["statistic"], p_value=c["p_value"], adjusted_p=c["adjusted_p"],
        correction="Holm over three (E3.a, E3.c, E3.d)", effect_size=c["mean_differential"],
        effect_size_kind="mean loss differential", interval=c["interval"],
        interval_kind="block bootstrap over blocks of seven origins", confirmatory=True,
        source=f"Results/full-v17/e3.json#/contrasts/{name}")
d = rec["prior_diagnostic"]["differential"]
add(comparison="E3.b diagnostic: with prior vs without prior", hypothesis="H4", experiment="E3",
    contrast="E3.b", test=DM, statistic=d["statistic"], p_value=d["p_value"],
    effect_size=d["mean_differential"], effect_size_kind="mean loss differential (with prior minus without)",
    interval=d["interval"], confirmatory=False,
    note="diagnostic outside the confirmatory family; no verdict",
    source="Results/full-v17/e3.json#/prior_diagnostic/differential")

# E4: the bootstrap readings declared in the matrix (E4.b residual ACF, E4.c median ratio).
rec = load("full-v17/e4.json")
for sched, block, prefix in (("alternative", rec, "#"), ("nominal", rec["nominal_schedule"], "#/nominal_schedule")):
    for group, lags in block["E4.b"]["rows"].items():
        for lag_name, r in lags.items():
            add(comparison=f"E4.b {sched} schedule group {group}: residual ACF at {r['lag_hours']} h",
                hypothesis="H5", experiment="E4", proposal_hypothesis="H3b", contrast="E4.b",
                schedule=sched, group=group, test="bootstrap over residual days (declared in the protocol)",
                statistic=r["acf"], statistic_kind="residual autocorrelation", interval=r["interval"],
                interval_contains_zero=r["contains_zero"], confirmatory=True,
                source=f"Results/full-v17/e4.json{prefix}/E4.b/rows/{group}/{lag_name}")
    for group, parts in block["E4.c"]["rows"].items():
        for part, r in parts.items():
            add(comparison=f"E4.c {sched} schedule group {group} {part}: off-schedule to class-hours median ratio",
                hypothesis="H5", experiment="E4", proposal_hypothesis="H3b", contrast="E4.c",
                schedule=sched, group=group, test="bootstrap interval over days (declared in the protocol)",
                statistic=r["ratio"], statistic_kind="median ratio", interval=r["interval"],
                threshold=rec["off_ratio_limit"], holds=r["holds"], confirmatory=r["in_verdict"],
                source=f"Results/full-v17/e4.json{prefix}/E4.c/rows/{group}/{part}")

# E6: two contrasts, Holm-corrected together.
rec = load("full-v17/e6.json")
a, b = rec["E6.a"], rec["E6.b"]
add(comparison="E6.a band error: eta selected vs eta zero", hypothesis="H6", experiment="E6",
    proposal_hypothesis="H4a", contrast="E6.a",
    test="paired block bootstrap over blocks of 168 h of the test block (declared in the protocol)",
    p_value=a["p_value"], adjusted_p=a["adjusted_p"], correction="Holm over two (E6.a, E6.b)",
    effect_size=a["difference"], effect_size_kind="band error difference (eta minus eta zero)",
    interval=a["interval"], confirmatory=True, source="Results/full-v17/e6.json#/E6.a")
add(comparison="E6.b hourly NRMSE non-inferiority: eta selected vs eta zero", hypothesis="H6",
    experiment="E6", proposal_hypothesis="H4a", contrast="E6.b", test=b["test"],
    statistic=b["statistic"], p_value=b["p_value"], adjusted_p=b["adjusted_p"],
    correction="Holm over two (E6.a, E6.b)", effect_size=b["difference_pp"],
    effect_size_kind="NRMSE difference in percentage points", interval=b["interval"],
    margin=b["margin_pp"], margin_kind="percentage points of NRMSE", holds=b["holds"],
    confirmatory=True, source="Results/full-v17/e6.json#/E6.b")

# E7: pooled contrasts and per-group contrasts (Holm within each group); E7.c descriptive.
rec = load("full-v17/e7.json")
GW = "unconditional Giacomini-White, constant test function, one degree of freedom"
for name, c in rec["contrasts"].items():
    add(comparison=f"{name} pooled", hypothesis="H7", experiment="E7", proposal_hypothesis="H5",
        contrast=name, test=GW if name == "E7.a" else DM, statistic=c["statistic"],
        p_value=c["p_value"], adjusted_p=c["adjusted_p"], correction="Holm (E7.a, E7.b)",
        effect_size=c["mean_differential"], effect_size_kind="mean loss differential",
        interval=c["interval"], dm_descriptive=c.get("dm_descriptive"), confirmatory=True,
        note="pooled reading of the v08 rule; the declared verdict is per group",
        source=f"Results/full-v17/e7.json#/contrasts/{name}")
for group, contrasts in rec["contrasts_by_group"].items():
    for name in ("E7.a", "E7.b", "E7.c"):
        c = contrasts[name]
        if c.get("p_value") is None:
            continue  # the validation gate discarded the correction: no test was run
        add(comparison=f"{name} group {group}", hypothesis="H7", experiment="E7",
            proposal_hypothesis="H5", contrast=name, group=group,
            test=GW if name == "E7.a" else DM, statistic=c["statistic"], p_value=c["p_value"],
            adjusted_p=c.get("adjusted_p"),
            correction="Holm within the group (E7.a, E7.b)" if name != "E7.c" else None,
            effect_size=c["mean_differential"], effect_size_kind="mean loss differential",
            interval=c["interval"], dm_descriptive=c.get("dm_descriptive"),
            gain_pp=contrasts["gain_pp"] if name == "E7.a" else None,
            confirmatory=name != "E7.c",
            source=f"Results/full-v17/e7.json#/contrasts_by_group/{group}/{name}")

# E9: Clopper-Pearson criteria at level T.
rec = load("full-v18/e9.json")
kinds, crit, par = rec["T"]["kinds"], rec["T"]["criteria"], rec["parameters"]
CP = "exact Clopper-Pearson interval of a binomial proportion"
add(comparison="E9.a level T: reading rate, always-conditioned worlds", hypothesis="H9", experiment="E9",
    proposal_hypothesis="H6", contrast="E9.a", test=CP, statistic=kinds["always"]["read_proportion"],
    statistic_kind="proportion read", successes=kinds["always"]["read"], n=kinds["always"]["finished"],
    interval=kinds["always"]["read_interval"], alpha=par["alpha"], threshold=par["criterion"],
    criterion_lower=crit["E9.a"]["lower"], holds=crit["E9.a"]["met"], confirmatory=True,
    source="Results/full-v18/e9.json#/T/criteria/E9.a")
for kind, label in (("scheduled", "scheduled"), ("null", "weather-independent")):
    add(comparison=f"E9.b level T: abstention rate, {label} worlds", hypothesis="H9", experiment="E9",
        proposal_hypothesis="H6", contrast="E9.b", test=CP, statistic=kinds[kind]["abstain_proportion"],
        statistic_kind="proportion abstained", successes=kinds[kind]["abstained"], n=kinds[kind]["finished"],
        interval=kinds[kind]["abstain_interval"], alpha=par["alpha"], threshold=par["criterion"],
        criterion_lower=crit["E9.b"][kind]["lower"], holds=crit["E9.b"][kind]["met"], confirmatory=True,
        source=f"Results/full-v18/e9.json#/T/criteria/E9.b/{kind}")
cov = kinds["always"]["coverage_among_read"]
add(comparison="E9.c level T: coverage of the true time constant among read worlds", hypothesis="H9",
    experiment="E9", proposal_hypothesis="H6", contrast="E9.c", test=CP, statistic=cov["proportion"],
    statistic_kind="proportion covered", successes=cov["covered"], n=cov["read"], interval=cov["interval"],
    alpha=par["alpha"], threshold=par["criterion"], holds=crit["E9.c"]["met"], confirmatory=True,
    source="Results/full-v18/e9.json#/T/criteria/E9.c")

# E10: E10.a (non-inferiority) and E10.b (win rule) per level, mode and family.
rec = load("full-v22/e10.json")  # v22: the E10 re-run carries the declared interval on E10.a
for level, lv in rec["levels"].items():
    for i, r in enumerate(lv["e10a"]):
        add(comparison=f"E10.a level {level} {r['mode']} {r['family']}: assimilated vs {r['box']} (non-inferiority)",
            hypothesis="H10", experiment="E10", proposal_hypothesis="H7a", contrast="E10.a", level=level,
            mode=r["mode"], family=r["family"], comparator=r["box"],
            test="upper one-sided Diebold-Mariano with the Harvey-Leybourne-Newbold correction against a margin of 1 percentage point of NRMSE",
            statistic=r["statistic_upper"], p_value=r["p_noninferiority"], adjusted_p=r["holm_p"],
            correction="Holm" if r["holm_p"] is not None else None, effect_size=r["mean_differential"],
            effect_size_kind="mean loss differential (assimilated minus black box)", interval=r["interval"], interval_kind="moving-block bootstrap interval of the mean loss differential (blocks of 7 origins, 2000 repetitions; descriptive)", margin=r["margin"],
            margin_kind="loss units", comparator_test_nrmse=r["box_test_nrmse"], n=r["origins"],
            n_kind="origins", noninferior=r["noninferior"], confirmatory=r["confirmatory"], blind=lv["blind"],
            source=f"Results/full-v22/e10.json#/levels/{level}/e10a/{i}")
    for i, r in enumerate(lv["e10b"]):
        add(comparison=f"E10.b level {level} {r['mode']} {r['family']}: assimilated vs base without assimilation",
            hypothesis="H10", experiment="E10", proposal_hypothesis="H7b", contrast="E10.b", level=level,
            mode=r["mode"], family=r["family"], comparator="base_memory", test=DM,
            statistic=r["statistic"], p_value=r["p_value"], adjusted_p=r["holm_p"],
            correction="Holm" if r["holm_p"] is not None else None, effect_size=r["mean_differential"],
            effect_size_kind="mean loss differential (assimilated minus base)", interval=r["interval"],
            interval_kind="moving-block interval", n=r["origins"], n_kind="origins", win=r["win"],
            confirmatory=r["confirmatory"], blind=lv["blind"],
            source=f"Results/full-v22/e10.json#/levels/{level}/e10b/{i}")

# E12: E12.a (non-inferiority against the Kalman grey-box) per level, mode and family (protocol v21).
rec = load("full-v22/e12.json")  # v22: the E12 re-run carries the declared interval on E12.a
for level, lv in rec["levels"].items():
    for i, r in enumerate(lv["e12a"]):
        add(comparison=f"E12.a level {level} {r['mode']} {r['family']}: assimilated vs Kalman grey-box (non-inferiority)",
            hypothesis="H12", experiment="E12", proposal_hypothesis="H9", contrast="E12.a", level=level,
            mode=r["mode"], family=r["family"], comparator="kalman_greybox",
            test="upper one-sided Diebold-Mariano with the Harvey-Leybourne-Newbold correction against a margin of 1 percentage point of NRMSE",
            statistic=r.get("statistic_upper"), p_value=r.get("p_noninferiority"), adjusted_p=r.get("holm_p"),
            correction="Holm" if r.get("holm_p") is not None else None, effect_size=r.get("mean_differential"),
            effect_size_kind="mean loss differential (assimilated minus Kalman grey-box)", interval=r["interval"], interval_kind="moving-block bootstrap interval of the mean loss differential (blocks of 7 origins, 2000 repetitions; descriptive)", margin=r.get("margin"),
            margin_kind="loss units", comparator_test_nrmse=r.get("box_test_nrmse"), n=r.get("origins"),
            n_kind="origins", noninferior=r.get("noninferior"), confirmatory=r.get("confirmatory"), blind=lv["blind"],
            source=f"Results/full-v22/e12.json#/levels/{level}/e12a/{i}")

# E14: E14.a to E14.c (non-inferiority against the stronger comparators) per level, mode, family and
# comparator (protocol v23); the ablation E14.d is descriptive and has no row.
rec = load("full-v23/e14.json")
E14_NAMES = {"kalman_seasonal": "Kalman grey-box with daily and weekly disturbance",
             "sarimax": "regression with seasonal ARMA errors", "lightgbm_tuned": "tuned LightGBM"}
for level, lv in rec["levels"].items():
    for i, r in enumerate(lv["noninferiority"]):
        add(comparison=(f"{r['contrast']} level {level} {r['mode']} {r['family']}: assimilated vs "
                        f"{E14_NAMES[r['comparator']]} (non-inferiority)"),
            hypothesis="H14", experiment="E14", proposal_hypothesis="H11", contrast=r["contrast"], level=level,
            mode=r["mode"], family=r["family"], comparator=r["comparator"],
            test="upper one-sided Diebold-Mariano with the Harvey-Leybourne-Newbold correction against a margin of 1 percentage point of NRMSE",
            statistic=r.get("statistic_upper"), p_value=r.get("p_noninferiority"), adjusted_p=r.get("holm_p"),
            correction="Holm" if r.get("holm_p") is not None else None, effect_size=r.get("mean_differential"),
            effect_size_kind=f"mean loss differential (assimilated minus {E14_NAMES[r['comparator']]})",
            interval=r.get("interval"), interval_kind="moving-block bootstrap interval of the mean loss differential (blocks of 7 origins, 2000 repetitions; descriptive)",
            margin=r.get("margin"), margin_kind="loss units", comparator_test_nrmse=r.get("box_test_nrmse"),
            n=r.get("origins"), n_kind="origins", noninferior=r.get("noninferior"),
            lag1_autocorrelation=r.get("lag1_autocorrelation"), newey_west_p=r.get("newey_west_p"),
            newey_west_statistic=r.get("newey_west_statistic"), newey_west_bandwidth=r.get("newey_west_bandwidth"),
            confirmatory=r.get("confirmatory"), blind=lv["blind"],
            source=f"Results/full-v23/e14.json#/levels/{level}/noninferiority/{i}")

# E10 and E12: the lag-1 and Newey-West sensitivity that E14 records beside each decision, computed from the
# checkpointed forecasts of full-v22 by scripts/build_serial_dependence.py (Results/full-v22/serial-dependence.json).
SERIAL_DEPENDENCE = R / "full-v22" / "serial-dependence.json"
SERIAL_FIELDS = ("lag1_autocorrelation", "newey_west_p", "newey_west_statistic", "newey_west_bandwidth")


def merge_serial_dependence(rows, sidecar):
    """Copies of `rows` with the four sensitivity fields appended to every E10 and E12 row, read by the row's `source`;
    a row the sidecar leaves null keeps the null fields and the reason. Every other field and row is unchanged."""
    merged = []
    for row in rows:
        row = dict(row)
        if row.get("experiment") in ("E10", "E12"):
            entry = sidecar["rows"].get(row["source"])
            if entry is None:
                raise ValueError(f"no serial-dependence entry for {row['source']}")
            row.update({k: entry[k] for k in SERIAL_FIELDS})
            if not entry["reproduced"]:
                row["serial_dependence_reason"] = entry["reason"]
        merged.append(row)
    return merged


def document(rows):
    names = [r["comparison"] for r in rows]
    assert len(names) == len(set(names)), "duplicate comparison names"
    return {
        "stage": "full",
        "note": ("Every row copies a test recorded by the declared runs (E0-E8: Results/full-v17, protocol v17 "
                 "unchanged in v18; E9 and E11: Results/full-v18, protocol v18; E10 and E12: Results/full-v22, the re-run of protocol v22 that adds the declared interval; E14: "
                 "Results/full-v23, protocol v23). A field the record does not carry is "
                 "left out; the test names restate the protocol's declaration. E0, E8, E11, E13 and the ablation "
                 "E14.d declare no significance test and have no row. The E10 and E12 rows also carry the lag-1 "
                 "autocorrelation and the Newey-West sensitivity that E14 records (raw p, not Holm-adjusted), computed "
                 "from the checkpointed forecasts of full-v22 by scripts/build_serial_dependence.py into "
                 "Results/full-v22/serial-dependence.json; a row whose recorded test could not be reproduced there keeps "
                 "null fields and its serial_dependence_reason."),
        "tests": rows,
    }


if __name__ == "__main__":
    merged = merge_serial_dependence(rows, json.loads(SERIAL_DEPENDENCE.read_text()))
    (R / "significance_full.json").write_text(json.dumps(document(merged), indent=1) + "\n")
    print(len(merged), "rows")
