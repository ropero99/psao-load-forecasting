"""Export of the full-run records to the layout the dashboard reads (no verdicts are written, no approval file)."""

import json

from pi5rc_Benchmark.export_dashboard import SIGNIFICANCE_KEYS, export


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _records(src):
    row = {"mean_differential": -2.5, "statistic": -3.1, "p_value": 0.004, "adjusted_p": 0.02, "interval": [-4.0, -1.0], "origins": 48}
    _write(src / "e1.json", {"experiment": "e1", "scores": {"physics": {"pooled": 80.0, "group": {"S": 70.0}}, "lightgbm": {"pooled": 20.0, "group": {"S": 20.0}}},
                             "regime_significance": [{"regime": "scheduled", "left": "physics", "right": "lightgbm", **row}], "h1": {"scheduled": "not supported"}})
    _write(src / "e3.json", {"experiment": "e3", "contrasts": {"E3.a": row}, "verdicts": {"E3.a": "inconclusive"}, "scores": {"full": 5.0}})
    _write(src / "e6.json", {"experiment": "e6", "E6.a": {"difference": -0.01, "interval": [-0.02, 0.0], "p_value": 0.1, "adjusted_p": 0.2}, "E6.b": {"difference_pp": 0.1, "interval": [-0.2, 0.3], "p_value": 0.01, "adjusted_p": 0.02, "holds": True}, "verdict": "partially supported"})
    _write(src / "e7.json", {"experiment": "e7", "contrasts_by_group": {"S": {"E7.a": row, "E7.b": row, "E7.c": row}}, "verdict": {"S": "supported"}})


def test_the_significance_file_has_the_panel_keys_and_the_hypothesis_ids(tmp_path):
    _records(tmp_path / "src")
    export(tmp_path / "src", tmp_path / "product")
    rows = json.loads((tmp_path / "product/Results/significance_full.json").read_text())
    assert rows and all(set(SIGNIFICANCE_KEYS) <= set(r) for r in rows)
    ids = {(r["experiment"], r.get("hypothesis")) for r in rows}
    assert ("E1", "E1.a") in ids and ("E3", "E3.a") in ids and ("E6", "E6.a") in ids and ("E6", "E6.b") in ids and ("E7", "E7.c") in ids
    a = next(r for r in rows if r["hypothesis"] == "E3.a")
    assert a["p_adjusted"] == 0.02 and a["ci_low"] == -4.0 and a["ci_high"] == -1.0 and a["n"] == 48 and a["alpha"] == 0.05 and a["correction"] == "Holm"


def test_the_summary_and_tables_are_written_and_no_approval_or_discussion_file_is_created(tmp_path):
    _records(tmp_path / "src")
    export(tmp_path / "src", tmp_path / "product")
    summary = json.loads((tmp_path / "product/Results/summary.json").read_text())
    assert summary["e1"]["physics"] == 80.0 and summary["e1"]["lightgbm"] == 20.0
    assert list((tmp_path / "product/Results/tables").glob("*"))
    assert not (tmp_path / "product/Experimental_AGREED.md").exists() and not (tmp_path / "product/Results/discussion.json").exists()
