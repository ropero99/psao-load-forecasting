"""The public-level table (odd/tasks/public-level.md, S35): ONE table, as Markdown and CSV, built only from the records under
Results/public/<dataset>/<case>/. Synthetic records, no fits: every cell comes from a record, an absent record, arm or case is
'not run' and never a number, and the declared notes are the footer."""

import csv
import io
import json
from pathlib import Path

import pytest

from pi5rc_Benchmark import public_table as pt

ARMS = ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple", "physics")


def score(pooled):
    return {"pooled": pooled, "group": {"S": pooled}, "regime": {"always_conditioned": pooled}}


def mode_block(base, counts):
    return {label: {"origins": n, "scores": {a: base + i + k for k, a in enumerate((*ARMS, "hybrid"))}}
            for i, (label, n) in enumerate(counts.items())}


def public(val, test):
    return {"dataset": "x", "case": "x", "groups": ["S"], "origin_counts": {"validation": val, "test": test},
            "usable_hours": {"train": 900, "validation": 100, "test": 200}, "origin_records": {}}


def forecast(mode, base, val=5, test=25, by_mode=None, arms=ARMS):
    record = {"mode": mode, "scores": {a: score(base + i) for i, a in enumerate(arms)}, "public": public(val, test),
              "descriptive_only": test < 20, "parameter_counts": {"mlp_data_only_simple": {"S": 3009 if mode == "one_step" else 3768}, "physics_identified": 11}}
    if by_mode:
        record["by_mode"] = {label: {"origins": v["origins"], "scores": {a: s for a, s in v["scores"].items() if a in arms}} for label, v in by_mode.items()}
    return record


def e7(base, val=5, test=25, by_mode=None):
    record = {"scores": {"physics": score(base), "hybrid": score(base - 1), "blackbox": score(base + 7)}, "public": public(val, test),
              "descriptive_only": test < 20}
    if by_mode:
        record["by_mode"] = by_mode
    return record


def identification(g=100.0, verdict="partially supported"):
    return {"case": "N2", "verdict": verdict, "verdict_reason": "the interval straddles the tolerance", "g_eff_w_per_k": g, "relative_error": abs(g - 107) / 107,
            "scope": {"extended_segment_only": False, "note": ""},
            "reference": {"g_eff_w_per_k": 107.0, "tolerance": 0.25, "c_m_kwh_per_k": 17.8, "tau_h": 166.4, "c_m_band": 0.3},
            "bootstrap": {"repetitions": 100, "successful": 97, "interval_g_eff_w_per_k": [80.0, 120.0], "interval_relative_error": [0.01, 0.25]},
            "diagnostics": {"c_m_kwh_per_k": 0.9, "c_m_reference_kwh_per_k": 17.8, "tau_h": 4.2, "tau_reference_h": 166.4,
                            "expectation": "the prior is centred on 4.5 h, the reference is about 170 h, disagreement is expected"}}


def write_case(root, dataset, case, **records):
    folder = Path(root) / dataset / case
    folder.mkdir(parents=True)
    for name, record in records.items():
        (folder / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    (folder / "run-scale.json").write_text(json.dumps({"mode": "pilot"}), encoding="utf-8")


@pytest.fixture()
def results(tmp_path):
    root = tmp_path / "public"
    write_case(root, "annex71", "N2", e1=forecast("one_step", 20.0), e2=forecast("day_ahead", 30.0), e7=e7(31.0), identification=identification())
    # O5: the e2 record lacks the LightGBM arm and there is no e7 and no identification record
    write_case(root, "annex71", "O5", e1=forecast("one_step", 21.0, val=5, test=9), e2=forecast("day_ahead", 33.0, val=5, test=9, arms=("persistence", "dlinear", "mlp_data_only_simple", "physics")))
    counts = {"heating": 20, "cooling": 30, "other": 14}
    modes = mode_block(10.0, counts)
    write_case(root, "nzertf", "Y1", e1=forecast("one_step", 12.0, val=32, test=64, by_mode=modes), e2=forecast("day_ahead", 15.0, val=32, test=64, by_mode=modes),
               e7=e7(16.0, val=32, test=64, by_mode=modes))
    # nzertf Y2 has no folder at all
    return root


def table_of(results):
    return pt.build_table(pt.load_records(results))


def block(table, dataset, case):
    return next(b for b in table["cases"] if (b["dataset"], b["case"]) == (dataset, case))


def row(b, key):
    return next(r for r in b["rows"] if r["key"] == key)


# ---- layout ----

def test_one_block_per_case_in_the_declared_order_and_the_six_rows(results):
    table = table_of(results)
    assert [(b["dataset"], b["case"]) for b in table["cases"]] == [("annex71", "N2"), ("annex71", "O5"), ("nzertf", "Y1"), ("nzertf", "Y2")]
    for b in table["cases"]:
        assert [r["arm"] for r in b["rows"]] == ["Persistence", "LightGBM", "DLinear", "Simple MLP", "Physics", "Hybrid"]


def test_cells_come_from_the_records(results):
    b = block(table_of(results), "annex71", "N2")
    assert row(b, "persistence")["nrmse"] == {"1h": 20.0, "24h": 30.0}
    assert row(b, "physics")["nrmse"] == {"1h": 24.0, "24h": 34.0}
    assert row(b, "hybrid")["nrmse"] == {"1h": 30.0, "24h": 30.0}  # E7: exogenous inputs only, one record serves both horizons
    assert row(b, "persistence")["origins"] == {"validation": 5, "test": 25} and row(b, "persistence")["descriptive"] is False
    assert row(b, "hybrid")["origins"] == {"validation": 5, "test": 25}


def test_origin_counts_and_the_descriptive_flag_follow_the_records(results):
    b = block(table_of(results), "annex71", "O5")
    assert row(b, "persistence")["origins"] == {"validation": 5, "test": 9} and row(b, "persistence")["descriptive"] is True


def test_parameter_counts_are_the_records_own(results):
    b = block(table_of(results), "annex71", "N2")
    assert row(b, "persistence")["params"] == "0"
    assert "3009" in row(b, "mlp_data_only_simple")["params"] and "3768" in row(b, "mlp_data_only_simple")["params"]
    assert row(b, "physics")["params"].startswith("11 identified")
    assert row(b, "lightgbm")["params"] == pt.NOT_RECORDED and row(b, "dlinear")["params"] == pt.NOT_RECORDED
    assert row(b, "hybrid")["params"].startswith("11 identified") and pt.NOT_RECORDED in row(b, "hybrid")["params"]


# ---- missing arm, record and case ----

def test_an_absent_arm_and_an_absent_record_are_not_run_never_a_number(results):
    b = block(table_of(results), "annex71", "O5")
    assert row(b, "lightgbm")["nrmse"] == {"1h": 21.0 + 1, "24h": pt.NOT_RUN}  # e1 has it, e2 does not
    assert row(b, "hybrid")["nrmse"] == {"1h": pt.NOT_RUN, "24h": pt.NOT_RUN} and row(b, "hybrid")["origins"] == pt.NOT_RUN
    assert row(b, "hybrid")["params"] == pt.NOT_RUN and row(b, "hybrid")["descriptive"] == pt.NOT_RUN
    assert b["identification"]["status"] == pt.NOT_RUN


def test_a_missing_case_shows_not_run_in_every_cell_and_in_the_markdown(results):
    b = block(table_of(results), "nzertf", "Y2")
    for r in b["rows"]:
        assert r["nrmse"] == {"1h": pt.NOT_RUN, "24h": pt.NOT_RUN} and r["origins"] == pt.NOT_RUN and r["params"] == pt.NOT_RUN and r["descriptive"] == pt.NOT_RUN
        assert all(v == pt.NOT_RUN for v in r["by_mode"].values())
    md = pt.render_markdown(table_of(results))
    section = md.split("## nzertf Y2")[1].split("## ")[0]
    assert section.count(pt.NOT_RUN) >= 6 * 5


def test_an_empty_results_folder_gives_a_table_of_not_run(tmp_path):
    table = pt.build_table(pt.load_records(tmp_path / "nothing"))
    assert len(table["cases"]) == 4
    assert all(r["nrmse"] == {"1h": pt.NOT_RUN, "24h": pt.NOT_RUN} for b in table["cases"] for r in b["rows"])
    names = {"Persistence", "LightGBM", "DLinear", "Simple MLP", "Physics", "Hybrid"}
    rows = [c.split("|") for c in pt.render_markdown(table).splitlines() if c.startswith("| ") and c.split("|")[1].strip() in names]
    assert len(rows) == 24 and all(not any(ch.isdigit() for ch in cell) for r in rows for cell in r[2:-1])


# ---- NZERTF ----

def test_nzertf_adds_the_per_mode_cells_with_their_origin_counts(results):
    b = block(table_of(results), "nzertf", "Y1")
    phys = row(b, "physics")
    assert phys["by_mode"]["1h_heating"] == 14.0 and phys["by_mode"]["24h_cooling"] == 15.0  # base 10 + label index + arm index (4)
    assert phys["by_mode"]["1h_transition"] == 16.0
    assert b["mode_origins"] == {"heating": 20, "cooling": 30, "transition": 14}
    assert row(b, "hybrid")["by_mode"]["1h_heating"] == 15.0
    assert row(b, "persistence")["origins"] == {"validation": 32, "test": 64}


def test_an_annex_case_has_no_per_mode_cells(results):
    b = block(table_of(results), "annex71", "N2")
    assert b["by_mode"] is False and all(r["by_mode"] == {} for r in b["rows"])
    section = pt.render_markdown(table_of(results)).split("## annex71 N2")[1].split("## annex71 O5")[0]
    assert "heating" not in next(line for line in section.splitlines() if line.startswith("| Arm"))


def test_nzertf_identification_is_declared_not_identifiable(results):
    b = block(table_of(results), "nzertf", "Y1")
    assert b["identification"]["status"] == pt.NOT_IDENTIFIABLE == "not identifiable (G over COP)"
    assert pt.NOT_IDENTIFIABLE in pt.render_markdown(table_of(results)).split("## nzertf Y1")[1]


# ---- Annex 71 identification ----

def test_annex_identification_reads_the_record(results):
    ident = block(table_of(results), "annex71", "N2")["identification"]
    assert ident["status"] == "partially supported"
    assert ident["g_eff_w_per_k"] == 100.0 and ident["reference_w_per_k"] == 107.0 and ident["relative_error"] == pytest.approx(7 / 107)
    assert ident["interval_g_eff_w_per_k"] == [80.0, 120.0] and ident["interval_relative_error"] == [0.01, 0.25]
    assert ident["c_m_kwh_per_k"] == 0.9 and ident["tau_h"] == 4.2 and "disagreement is expected" in ident["expectation"]
    md = pt.render_markdown(table_of(results))
    assert "partially supported" in md and "disagreement is expected" in md


def test_a_partial_identification_record_shows_not_run_for_its_missing_fields(tmp_path):
    root = tmp_path / "public"
    partial = identification()
    del partial["diagnostics"], partial["bootstrap"]
    write_case(root, "annex71", "N2", identification=partial)
    ident = block(pt.build_table(pt.load_records(root)), "annex71", "N2")["identification"]
    assert ident["interval_g_eff_w_per_k"] == pt.NOT_RUN and ident["c_m_kwh_per_k"] == pt.NOT_RUN and ident["tau_h"] == pt.NOT_RUN
    assert ident["g_eff_w_per_k"] == 100.0


# ---- rendering and writing ----

def test_the_footer_carries_the_declared_notes(results):
    md = pt.render_markdown(table_of(results))
    notes = md.split("## Notes")[1]
    for key in ("one house per dataset", "winter main experiment", "spring", "setpoint", "dead band", "mask", "about 20 origins", "no physical parameters",
                "past consumption at 1 h", "unbounded", "H7c", "reference arms"):
        assert key.lower() in notes.lower(), key


def test_the_csv_has_one_line_per_case_and_arm_with_not_run_and_the_same_numbers(results):
    lines = list(csv.DictReader(io.StringIO(pt.render_csv(table_of(results)))))
    assert len(lines) == 24
    first = next(l for l in lines if (l["dataset"], l["case"], l["arm"]) == ("annex71", "N2", "Physics"))
    assert float(first["nrmse_1h_pooled"]) == 24.0 and first["origins_test"] == "25" and first["descriptive"] == "False"
    missing = next(l for l in lines if (l["dataset"], l["case"], l["arm"]) == ("nzertf", "Y2", "Hybrid"))
    assert missing["nrmse_1h_pooled"] == pt.NOT_RUN and missing["origins_test"] == pt.NOT_RUN
    assert float(next(l for l in lines if (l["case"], l["arm"]) == ("Y1", "Physics"))["nrmse_24h_cooling"]) == 15.0


def test_write_table_writes_markdown_and_csv_under_comparison_and_nothing_else(tmp_path, results):
    product = tmp_path / "product"
    target = product / "Results" / "public"
    target.parent.mkdir(parents=True)
    results.rename(target)
    paths = pt.write_table(product)
    assert sorted(p.name for p in paths) == ["public-table.csv", "public-table.md"]
    assert all(p.parent == target / "comparison" for p in paths)
    assert {p.relative_to(product).parts[:3] for p in product.rglob("*") if p.is_file() and "comparison" in p.parts} == {("Results", "public", "comparison")}
    assert (target / "comparison" / "public-table.md").read_text(encoding="utf-8").startswith("# Public-level table")


# ---- S36 M2: one scale per table ----

def scaled(record, mode="pilot", seeds=(42,), repetitions=1, bootstrap=10):
    return {**record, "scale": {"mode": mode, "seeds": list(seeds), "repetitions": repetitions, "bootstrap_repetitions": bootstrap, "commit": "abc1234"}}


def stamp_of(root, dataset, case, **scale):
    path = Path(root) / dataset / case / "run-scale.json"
    path.write_text(json.dumps({**scaled({}, **scale)["scale"]}), encoding="utf-8")


def test_a_table_of_records_of_one_scale_is_built_and_names_it(tmp_path):
    root = tmp_path / "public"
    write_case(root, "annex71", "N2", e1=scaled(forecast("one_step", 20.0)), e2=scaled(forecast("day_ahead", 30.0)))
    write_case(root, "nzertf", "Y1", e1=scaled(forecast("one_step", 12.0)))
    stamp_of(root, "annex71", "N2")
    stamp_of(root, "nzertf", "Y1")
    table = pt.build_table(pt.load_records(root))
    assert block(table, "annex71", "N2")["rows"][0]["nrmse"]["1h"] == 20.0


def test_a_table_refuses_records_of_two_modes_in_one_case(tmp_path):
    root = tmp_path / "public"
    write_case(root, "annex71", "N2", e1=scaled(forecast("one_step", 20.0), mode="pilot"), e2=scaled(forecast("day_ahead", 30.0), mode="declared", seeds=(42, 1337, 2026, 9999), repetitions=5, bootstrap=100))
    with pytest.raises(ValueError, match="mixed scales.*annex71/N2"):
        pt.build_table(pt.load_records(root))


def test_a_table_refuses_a_record_that_disagrees_with_the_stamp(tmp_path):
    root = tmp_path / "public"
    write_case(root, "annex71", "N2", e1=scaled(forecast("one_step", 20.0)))
    stamp_of(root, "annex71", "N2", mode="declared", seeds=(42, 1337, 2026, 9999), repetitions=5, bootstrap=100)
    with pytest.raises(ValueError, match="mixed scales"):
        pt.build_table(pt.load_records(root))


def test_a_table_refuses_cases_run_at_different_scales(tmp_path):
    root = tmp_path / "public"
    write_case(root, "annex71", "N2", e1=scaled(forecast("one_step", 20.0)))
    write_case(root, "annex71", "O5", e1=scaled(forecast("one_step", 21.0), mode="declared", seeds=(42, 1337, 2026, 9999), repetitions=5, bootstrap=100))
    with pytest.raises(ValueError, match="mixed scales"):
        pt.build_table(pt.load_records(root))


def test_a_refused_table_writes_nothing(tmp_path):
    product = tmp_path / "product"
    root = product / "Results" / "public"
    write_case(root, "annex71", "N2", e1=scaled(forecast("one_step", 20.0)))
    write_case(root, "annex71", "O5", e1=scaled(forecast("one_step", 21.0), seeds=(1,)))
    with pytest.raises(ValueError, match="mixed scales"):
        pt.write_table(product)
    assert not (root / "comparison").exists()


# ---- S36 m1: the protocol label ----

def test_the_table_text_names_protocol_v17(results):
    text = pt.render_markdown(table_of(results))
    assert "protocol v17" in text and "v13" not in text and "v13" not in Path(pt.__file__).read_text(encoding="utf-8")
