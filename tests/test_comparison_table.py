"""The comparison table of the toy (S19 of the toy-gate task): ONE table, as Markdown and CSV, built only from the run records
under Results/toy-gate/<world>/. Synthetic records, no fits: every cell comes from a record, an absent record is
'not run' and never a number, the black boxes carry 'n/a, no physical parameters', and the declared notes are the footer."""

import csv
import io
import json
from pathlib import Path

import pytest

from pi5rc_Benchmark import comparison_table as ct

GROUPS = ("S", "A", "C", "L")
BLACK_BOXES = ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple")


def score(pooled, scheduled=None, always=None):
    return {"pooled": pooled, "regime": {"scheduled": pooled + 1 if scheduled is None else scheduled, "always_conditioned": pooled - 1 if always is None else always},
            "group": {g: pooled for g in GROUPS}}


def forecast_record(mode, base):
    """E1 (one_step) or E2 (day_ahead): the black boxes, the MLP and the physics arm."""
    one = mode == "one_step"
    return {"mode": mode, "scores": {"persistence": score(base + 10), "lightgbm": score(base + 2), "dlinear": score(base + 6),
                                     "mlp_data_only_simple": score(base + 4), "physics": score(base)},
            "parameter_counts": {"mlp_data_only_simple": {g: 3009 if one else 3768 for g in GROUPS}, "physics_identified": 11}}


def e7c_record(base):
    tau = {g: {"tau_hat": 5.5, "tau_true": 5.0, "relative_error": 0.1} for g in GROUPS}
    return {
        "scores": {"hybrid": score(base - 1), "physics": score(base)},
        "comparison": {
            "nrmse_summed": {"physics_grouped": base + 0.5, "hybrid_grouped": base - 0.5, "physics_aggregate": base + 9, "hybrid_aggregate": base + 8, "true_parameter": base - 2},
            "true_parameter": {"scores": score(base - 2), "identified_parameters": 0, "trainable_parameters": 0, "fitted": False,
                               "tau_relative_error": {g: 0.0 for g in GROUPS}, "convention": "emitter from the true parameters"},
            "tau": {"grouped": tau, "aggregate": {"tau_hat": 8.0, "tau_true_energy_weighted": 6.0, "relative_error": 1 / 3, "diagnostic": True,
                                                  "convention": "energy-weighted mean of the true taus, diagnostic"}},
            "parameter_counts": {"physics_identified_per_group": 11, "corrector_trainable_per_group": 497, "groups": 4, "aggregate_groups": 1},
        },
    }


def world(base):
    return {"e1": forecast_record("one_step", base), "e2": forecast_record("day_ahead", base + 3), "e7c": e7c_record(base)}


def build(records):
    return ct.build_table(records)


def rows(table, w):
    return {r["key"]: r for r in table["worlds"][w]}


def test_the_rows_are_the_nine_declared_arms_in_the_declared_order_in_both_worlds():
    table = build({"T0a": world(5.0), "T0b": world(8.0)})
    assert list(table["worlds"]) == ["T0a", "T0b"]
    names = [r["arm"] for r in table["worlds"]["T0a"]]
    assert names == ["Persistence", "LightGBM", "DLinear", "Simple MLP", "Aggregate physics", "Aggregate hybrid", "Grouped physics", "Grouped hybrid", "True-parameter arm"]
    assert [r["arm"] for r in table["worlds"]["T0b"]] == names


def test_a_number_cell_is_the_value_of_its_record_at_its_horizon():
    r = rows(build({"T0a": world(5.0), "T0b": world(8.0)}), "T0a")
    assert r["lightgbm"]["nrmse"]["1h"]["pooled"] == 7.0 and r["lightgbm"]["nrmse"]["24h"]["pooled"] == 10.0  # E1 at 1 h, E2 at 24 h
    assert r["lightgbm"]["nrmse"]["1h"]["scheduled"] == 8.0 and r["lightgbm"]["nrmse"]["24h"]["always_conditioned"] == 9.0
    assert r["grouped_physics"]["nrmse"]["1h"]["pooled"] == 5.0 and r["grouped_physics"]["nrmse"]["24h"]["pooled"] == 8.0
    assert r["grouped_hybrid"]["nrmse"]["1h"]["pooled"] == 4.0  # E7c, exogenous inputs only: the same windows at both horizons
    assert r["grouped_hybrid"]["nrmse"]["24h"]["pooled"] == 4.0
    assert r["true_parameter"]["nrmse"]["1h"]["pooled"] == 3.0
    assert r["aggregate_hybrid"]["nrmse"]["24h"]["pooled"] == 13.0 and r["aggregate_hybrid"]["nrmse"]["24h"]["scheduled"] == "n/a, one group"
    assert r["aggregate_hybrid"]["pooled_is_summed_series"] is True
    assert r["grouped_hybrid"]["summed"] == 4.5 and r["grouped_physics"]["summed"] == 5.5


def test_an_absent_record_is_not_run_never_a_number():
    records = {"T0a": world(5.0), "T0b": world(8.0)}
    del records["T0b"]["e1"]
    table = build(records)
    r = rows(table, "T0b")
    for key in ("persistence", "lightgbm", "dlinear", "mlp_data_only_simple", "grouped_physics"):
        cells = r[key]["nrmse"]["1h"]
        assert set(cells.values()) == {ct.NOT_RUN}, key
        assert r[key]["nrmse"]["24h"]["pooled"] != ct.NOT_RUN  # E2 is there
    assert r["grouped_hybrid"]["nrmse"]["1h"]["pooled"] == 7.0  # not from E1, so it stays
    assert rows(table, "T0a")["lightgbm"]["nrmse"]["1h"]["pooled"] == 7.0
    md = ct.render_markdown(table)
    assert ct.NOT_RUN in md
    assert "nan" not in md.lower().replace("nan%", "")


def test_a_missing_arm_inside_a_present_record_and_a_missing_world_are_not_run_too():
    records = {"T0a": world(5.0)}
    del records["T0a"]["e1"]["scores"]["dlinear"]
    del records["T0a"]["e7c"]["comparison"]["nrmse_summed"]["physics_aggregate"]
    table = build(records)
    assert rows(table, "T0a")["dlinear"]["nrmse"]["1h"]["pooled"] == ct.NOT_RUN
    assert rows(table, "T0a")["aggregate_physics"]["nrmse"]["24h"]["pooled"] == ct.NOT_RUN
    assert {c for r in table["worlds"]["T0b"] for h in r["nrmse"].values() for c in h.values()} == {ct.NOT_RUN}
    assert all(r["params"]["text"] == ct.NOT_RUN for r in table["worlds"]["T0b"] if r["key"] not in ("persistence", "true_parameter"))


def test_the_grouped_hybrid_falls_back_to_the_e7_record_when_e7c_is_absent_and_names_its_source():
    records = {"T0a": world(5.0), "T0b": world(8.0)}
    records["T0b"]["e7"] = {"scores": {"hybrid": score(6.5)}}
    del records["T0b"]["e7c"]
    r = rows(build(records), "T0b")
    assert r["grouped_hybrid"]["nrmse"]["24h"]["pooled"] == 6.5 and r["grouped_hybrid"]["sources"]["nrmse"] == "e7"
    assert rows(build(records), "T0a")["grouped_hybrid"]["sources"]["nrmse"] == "e7c"
    assert r["true_parameter"]["nrmse"]["1h"]["pooled"] == ct.NOT_RUN


def test_parameter_counts_come_from_the_records_and_physical_identification_from_the_tau_readings():
    r = rows(build({"T0a": world(5.0), "T0b": world(8.0)}), "T0a")
    assert r["mlp_data_only_simple"]["params"]["text"] == "3009 per group at 1 h, 3768 at 24 h (x 4 groups)"
    assert r["grouped_physics"]["params"]["identified"] == 44 and r["aggregate_physics"]["params"]["identified"] == 11
    assert r["grouped_hybrid"]["params"]["identified"] == 44 and r["grouped_hybrid"]["params"]["trainable"] == 4 * 497
    assert r["aggregate_hybrid"]["params"]["trainable"] == 497 and r["aggregate_hybrid"]["params"]["identified"] == 11
    assert r["true_parameter"]["params"]["identified"] == 0 and r["true_parameter"]["params"]["trainable"] == 0
    assert r["persistence"]["params"]["text"] == "0"
    assert r["lightgbm"]["params"]["text"] == ct.NOT_RECORDED
    for key in BLACK_BOXES:
        assert r[key]["identification"]["text"] == "n/a, no physical parameters"
    g = r["grouped_physics"]["identification"]
    assert g["tau_error"]["S"] == 0.1 and g["tau_error"]["L"] == 0.1 and g["diagnostic"] == {"A": 0.1, "C": 0.1}
    assert "A 10.0 % and C 10.0 % (diagnostic)" in g["text"] and "S 10.0 %" in g["text"]
    assert r["grouped_hybrid"]["identification"]["tau_error"]["S"] == 0.1
    a = r["aggregate_physics"]["identification"]
    assert a["aggregate_diagnostic"] == pytest.approx(1 / 3) and "diagnostic" in a["text"] and "energy-weighted" in a["text"]
    assert r["true_parameter"]["identification"]["tau_error"] == {"S": 0.0, "L": 0.0} and "by construction" in r["true_parameter"]["identification"]["text"]


def test_identification_without_the_comparison_record_is_not_run_but_the_black_boxes_stay_not_applicable():
    records = {"T0a": world(5.0)}
    del records["T0a"]["e7c"]
    r = rows(build(records), "T0a")
    assert r["grouped_physics"]["identification"]["text"] == ct.NOT_RUN and r["aggregate_hybrid"]["identification"]["text"] == ct.NOT_RUN
    assert r["persistence"]["identification"]["text"] == "n/a, no physical parameters"


def test_markdown_has_two_blocks_one_header_per_block_and_the_declared_footer():
    md = ct.render_markdown(build({"T0a": world(5.0), "T0b": world(8.0)}))
    assert md.count("## T0a") == 1 and md.count("## T0b") == 1
    for needle in ("Black boxes carry no physical parameters", "past consumption at 1 h", "shares the generator family", "energy-weighted", "diagnostic"):
        assert needle in md
    assert md.index("## T0a") < md.index("## T0b") < md.index("Notes")
    header = [line for line in md.splitlines() if line.startswith("| Arm")]
    assert len(header) == 2 and "NRMSE 1 h" in header[0] and "NRMSE 24 h" in header[0] and "Identification" in header[0]


def test_csv_has_one_line_per_world_and_arm_with_the_same_cells():
    table = build({"T0a": world(5.0), "T0b": world(8.0)})
    lines = list(csv.DictReader(io.StringIO(ct.render_csv(table))))
    assert len(lines) == 18 and {line["world"] for line in lines} == {"T0a", "T0b"}
    first = next(line for line in lines if line["world"] == "T0a" and line["arm"] == "LightGBM")
    assert first["nrmse_1h_pooled"] == "7.0" and first["nrmse_24h_pooled"] == "10.0" and first["identification"] == "n/a, no physical parameters"
    absent = list(csv.DictReader(io.StringIO(ct.render_csv(build({"T0a": world(5.0)})))))
    assert {line["nrmse_24h_pooled"] for line in absent if line["world"] == "T0b"} == {ct.NOT_RUN}


def test_load_records_reads_the_world_folders_and_skips_what_is_absent(tmp_path):
    base = tmp_path / "toy-gate"
    (base / "T0a").mkdir(parents=True)
    (base / "T0a" / "e1.json").write_text(json.dumps(forecast_record("one_step", 5.0)))
    (base / "T0a" / "run-scale.json").write_text("{}")
    records = ct.load_records(base)
    assert set(records["T0a"]) == {"e1"} and records["T0b"] == {}


def test_write_table_writes_markdown_and_csv_under_results_comparison(tmp_path):
    product = tmp_path / "pi5rc"
    for w, base in (("T0a", 5.0), ("T0b", 8.0)):
        (product / "Results/toy-gate" / w).mkdir(parents=True)
        for name, rec in world(base).items():
            (product / "Results/toy-gate" / w / f"{name}.json").write_text(json.dumps(rec))
    paths = ct.write_table(product)
    assert {p.name for p in paths} == {"comparison-table.md", "comparison-table.csv"}
    assert all(p.parent == product / "Results/comparison" and p.exists() for p in paths)
    assert "Grouped hybrid" in (product / "Results/comparison/comparison-table.md").read_text()
