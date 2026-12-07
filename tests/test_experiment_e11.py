"""E11 of protocol v18: the additive explanation of the assimilated forecast (pi5rc_Benchmark.experiment_e11)."""

from __future__ import annotations

import json

import pytest

from pi5rc.explanation import PARTS
from pi5rc_Benchmark import experiment_e10 as e10
from pi5rc_Benchmark import experiment_e11 as e11

from test_experiment_e10 import TINY, _fake_baselines


def _explain(calendar, direct, memory, correction, memory_shift=1.0, measured_shift=2.0):
    summary = {"covariance_share": dict(zip(PARTS, (calendar, direct, memory, correction))),
               "test_std": {p: 0.5 for p in PARTS}, "mean_abs": {p: 1.0 for p in PARTS},
               "level_shift_vs_train": {"calendar": 0.0, "weather_direct": 0.1, "thermal_memory": memory_shift},
               "measured_level_shift_vs_train": measured_shift}
    return {mode: summary for mode in e10.MODES}


def _record():
    units_t = {
        "always-1": {"regime": "always_conditioned", "kind": "always", "explain": _explain(0.2, 0.3, 0.4, 0.1)},
        "always-2": {"regime": "always_conditioned", "kind": "always", "explain": _explain(0.4, 0.2, 0.2, 0.2, 3.0)},
        "scheduled-1": {"regime": "scheduled", "kind": "scheduled", "explain": _explain(0.7, 0.1, 0.1, 0.1)},
    }
    units_c = {g: {"regime": r, "explain": _explain(0.5, 0.1, 0.3, 0.1)}
               for g, r in (("S", "always_conditioned"), ("L", "always_conditioned"), ("A", "scheduled"), ("C", "scheduled"))}
    units_p = {"Y1": {"regime": "always_conditioned", "explain": _explain(0.5, 0.1, 0.3, 0.1)}}
    return {"experiment": "E10", "levels": {"T": {"units": units_t}, "P": {"units": units_p}, "C": {"units": units_c}}}


# no_verdict
def test_e11_reads_levels_t_and_c_only_and_carries_no_verdict():
    record = e11.run_e11(_record())
    assert set(record["levels"]) == {"T", "C"}
    assert record["verdict"] is None and record["exploratory"] is True
    assert "verdict" not in record["levels"]["T"]


# shares_sum_to_one_per_group_and_kind
def test_level_t_is_summarized_per_kind_as_the_mean_over_its_worlds():
    record = e11.run_e11(_record())
    always = record["levels"]["T"]["by_kind"]["always"]["day_ahead"]
    assert always["worlds"] == 2
    assert always["covariance_share"]["thermal_memory"] == pytest.approx(0.3)
    assert always["covariance_share"]["calendar"] == pytest.approx(0.3)
    assert sum(always["covariance_share"].values()) == pytest.approx(1.0)
    assert always["level_shift_supplied_by_memory"] == pytest.approx(2.0)
    assert always["measured_level_shift"] == pytest.approx(2.0)
    assert always["weather_share"] == pytest.approx(0.25 + 0.3)
    direction = record["levels"]["T"]["expected_direction"]["day_ahead"]
    assert direction["always_weather_share"] > direction["scheduled_weather_share"]
    assert direction["observed"] is True and direction["tested"] is False


def test_level_c_is_reported_per_group_and_the_table_follows_the_expected_report():
    record = e11.run_e11(_record())
    groups = record["levels"]["C"]["by_group"]
    assert set(groups) == {"S", "L", "A", "C"}
    for row in groups.values():
        assert sum(row["day_ahead"]["covariance_share"].values()) == pytest.approx(1.0)
    rows = record["table"]
    assert {(r["level"], r["group_or_kind"]) for r in rows if r["mode"] == "day_ahead"} == {
        ("T", "always"), ("T", "scheduled"), ("C", "S"), ("C", "L"), ("C", "A"), ("C", "C")}
    assert {"calendar_share", "weather_direct_share", "thermal_memory_share", "assimilated_correction_share",
            "measured_level_shift", "level_shift_supplied_by_memory"} <= set(rows[0])


def test_e11_reads_a_real_e10_record():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e10, "_toy_module", lambda: TINY)
        patch.setattr(e10, "baseline_predictions", _fake_baselines)
        record = e10.run_e10("unused", toy_seeds=(3,), levels=("T",), draws=e10.draw_seeds()[:1])
    out = e11.run_e11(record)
    json.dumps(out)
    assert set(out["levels"]) == {"T"}
    for kind in ("always", "scheduled"):
        shares = out["levels"]["T"]["by_kind"][kind]["one_step"]["covariance_share"]
        assert sum(shares.values()) == pytest.approx(1.0)
