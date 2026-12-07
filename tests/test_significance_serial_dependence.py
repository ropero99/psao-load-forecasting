"""The E10 and E12 rows of Results/significance_full.json carry the lag-1 and Newey-West sensitivity of E14.

`scripts/build_serial_dependence.py` computes the four fields from the checkpointed forecasts into
Results/full-v22/serial-dependence.json; `scripts/build_significance_full.py` merges them into the E10 and E12 rows and
leaves every other field, and every other row, as it was.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "pi5rc" / "Results"
SIDECAR = RESULTS / "full-v22" / "serial-dependence.json"
FIELDS = {"lag1_autocorrelation", "newey_west_p", "newey_west_statistic", "newey_west_bandwidth"}


def _builder():
    spec = importlib.util.spec_from_file_location("build_significance_full", ROOT / "scripts" / "build_significance_full.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # builds the rows from the records; writes nothing unless run as a script
    return module


def test_merge_adds_the_four_fields_to_e10_and_e12_rows_only():
    builder = _builder()
    rows = [{"experiment": "E10", "comparison": "a", "statistic": 1.5, "source": "s/a"},
            {"experiment": "E12", "comparison": "b", "statistic": -2.0, "source": "s/b"},
            {"experiment": "E14", "comparison": "c", "statistic": 0.5, "source": "s/c"}]
    before = copy.deepcopy(rows)
    sidecar = {"rows": {"s/a": {"lag1_autocorrelation": 0.1, "newey_west_p": 0.02, "newey_west_statistic": -2.1,
                                "newey_west_bandwidth": 3, "reproduced": True, "alignment": {}},
                        "s/b": {"lag1_autocorrelation": None, "newey_west_p": None, "newey_west_statistic": None,
                                "newey_west_bandwidth": None, "reproduced": False, "reason": "no checkpoint"}}}
    merged = builder.merge_serial_dependence(rows, sidecar)
    assert rows == before  # the input is not mutated
    assert merged[0] == {**before[0], "lag1_autocorrelation": 0.1, "newey_west_p": 0.02, "newey_west_statistic": -2.1,
                         "newey_west_bandwidth": 3}
    assert merged[1] == {**before[1], **dict.fromkeys(FIELDS), "serial_dependence_reason": "no checkpoint"}
    assert merged[2] == before[2]


def test_merge_refuses_an_e10_or_e12_row_the_sidecar_does_not_hold():
    builder = _builder()
    with pytest.raises(ValueError, match="s/a"):
        builder.merge_serial_dependence([{"experiment": "E10", "source": "s/a"}], {"rows": {}})


def test_recorded_table_is_the_merge_of_the_records_and_the_sidecar():
    builder = _builder()
    sidecar = json.loads(SIDECAR.read_text())
    merged = builder.merge_serial_dependence(builder.rows, sidecar)
    table = json.loads((RESULTS / "significance_full.json").read_text())
    assert table == builder.document(merged)
    assert len(table["tests"]) == len(builder.rows) == 182
    target = [(old, new) for old, new in zip(builder.rows, table["tests"]) if old["experiment"] in ("E10", "E12")]
    assert len(target) == 60
    for old, new in target:
        assert {k: new[k] for k in old} == old  # every recorded field unchanged
        added = set(new) - set(old)
        assert FIELDS <= added <= FIELDS | {"serial_dependence_reason"}
        assert ("serial_dependence_reason" in added) == (new["newey_west_p"] is None)
    for old, new in zip(builder.rows, table["tests"]):
        if old["experiment"] not in ("E10", "E12"):
            assert new == old
    assert "serial-dependence.json" in table["note"]


def test_sidecar_rows_reproduce_the_recorded_tests():
    sidecar = json.loads(SIDECAR.read_text())
    assert len(sidecar["rows"]) == 60
    for key, entry in sidecar["rows"].items():
        if not entry["reproduced"]:
            assert entry["reason"] and all(entry[f] is None for f in FIELDS), key
            continue
        a = entry["alignment"]
        for recorded, recomputed in (("statistic_recorded", "statistic_recomputed"),
                                     ("effect_size_recorded", "effect_size_recomputed")):
            assert abs(a[recorded] - a[recomputed]) <= sidecar["tolerance"] * max(1.0, abs(a[recorded])), key
        assert -1 <= entry["lag1_autocorrelation"] <= 1 and 0 <= entry["newey_west_p"] <= 1, key
        assert entry["newey_west_bandwidth"] == int(4 * (a["origins"] / 100) ** (2 / 9)), key


def test_e14_rows_carry_the_discussion_id_and_the_proposal_hypothesis():
    # The E10 and E12 rows tag the discussion's id (H10, H12) and the proposal's hypothesis apart; E14 does the same.
    rows = _builder().rows
    assert {(r["hypothesis"], r["proposal_hypothesis"]) for r in rows if r["experiment"] == "E14"} == {("H14", "H11")}
    assert {r["hypothesis"] for r in rows if r["experiment"] == "E10"} == {"H10"}
    assert {r["hypothesis"] for r in rows if r["experiment"] == "E12"} == {"H12"}
    assert all("proposal_hypothesis" in r for r in rows if r["experiment"] in ("E10", "E12", "E14"))


def test_every_e10_and_e12_row_is_reproduced_and_filled():
    # The one E12 unit the run left without a checkpoint (toy always-93200) is recomputed in memory and passes the
    # alignment proof, so no row keeps null fields.
    sidecar = json.loads(SIDECAR.read_text())
    assert all(entry["reproduced"] for entry in sidecar["rows"].values())
    recomputed = sidecar["provenance"]["e12"]["unit_row_checkpoints"]["T/always-93200"]
    assert recomputed.startswith("recomputed in memory")
    table = json.loads((RESULTS / "significance_full.json").read_text())
    for row in table["tests"]:
        if row["experiment"] in ("E10", "E12"):
            assert "serial_dependence_reason" not in row and all(row[f] is not None for f in FIELDS), row["comparison"]
