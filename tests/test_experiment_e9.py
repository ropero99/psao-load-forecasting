"""Invariants of pi5rc_Benchmark.experiment_e9, protocol v18 E9: the reading rule of the time constant."""

from pathlib import Path

import pytest
from scipy import stats

from pi5rc.frequency_reading import LINEAR_THRESHOLD, NULL_THRESHOLD, reading_rule
from pi5rc_Benchmark.experiment_e9 import (CAMPUS_GROUPS, PUBLIC_CASES, __provenance__, campus_reading,
                                           clopper_pearson, level_t_summary, run_e9, verdict)

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
needs_data = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")


def test_clopper_pearson_interval():
    lo, hi = clopper_pearson(24, 24)
    assert lo == pytest.approx(0.025 ** (1 / 24), rel=1e-12) and hi == 1.0
    lo, hi = clopper_pearson(0, 24)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 24), rel=1e-12)
    lo, hi = clopper_pearson(18, 24)
    assert lo == pytest.approx(stats.beta.ppf(.025, 18, 7)) and hi == pytest.approx(stats.beta.ppf(.975, 19, 6))
    assert clopper_pearson(0, 0) == (None, None)
    assert clopper_pearson(22, 24)[0] < 0.75 <= clopper_pearson(24, 24)[0]


def _criteria(a=True, b_scheduled=True, b_null=True, c=True):
    return {"E9.a": {"met": a}, "E9.b": {"scheduled": {"met": b_scheduled}, "null": {"met": b_null}},
            "E9.c": {"met": c}}


def test_hypothesis_matrix_verdict():
    """v18 E9: supported when E9.a, both E9.b and E9.c meet; partially supported when E9.c alone fails or only one
    abstention kind meets; not supported when E9.a or both E9.b fail; inconclusive when fewer than 20 worlds finish."""
    full = {"always": 24, "scheduled": 24, "null": 24}
    assert verdict(_criteria(), full) == "supported"
    assert verdict(_criteria(c=False), full) == "partially supported"
    assert verdict(_criteria(b_null=False), full) == "partially supported"
    assert verdict(_criteria(b_scheduled=False, c=False), full) == "partially supported"
    assert verdict(_criteria(a=False), full) == "not supported"
    assert verdict(_criteria(b_scheduled=False, b_null=False), full) == "not supported"
    assert verdict(_criteria(), {**full, "null": 19}) == "inconclusive"
    assert verdict(_criteria(a=False), {**full, "always": 19}) == "inconclusive"


def test_campus_roles():
    assert CAMPUS_GROUPS == ("S", "L", "A", "C")
    assert campus_reading("S", True) == ("read", True)
    assert campus_reading("L", False) == ("read", False)
    assert campus_reading("A", True) == ("diagnostic", False)
    assert campus_reading("C", True) == ("diagnostic", False)


def test_level_t_summary_counts_and_criteria():
    """Proportions are taken over the finished worlds of each kind; coverage only among read always worlds."""
    def row(kind, read, covers=True, finished=True, err=0.1):
        return {"kind": kind, "finished": finished, "read": read, "covers": covers, "log_tau_error": err}
    rows = ([row("always", True) for _ in range(23)] + [row("always", True, covers=False, err=-0.4)]
            + [row("scheduled", False) for _ in range(24)] + [row("null", False) for _ in range(20)]
            + [row("null", True) for _ in range(3)] + [row("null", False, finished=False)])
    summary = level_t_summary(rows)
    kinds = summary["kinds"]
    assert (kinds["always"]["read"], kinds["always"]["finished"]) == (24, 24)
    assert kinds["null"]["finished"] == 23 and kinds["null"]["abstained"] == 20
    assert kinds["always"]["coverage_among_read"]["covered"] == 23
    assert kinds["always"]["median_abs_log_tau_error_among_read"] == pytest.approx(0.1)
    crit = summary["criteria"]
    assert crit["E9.a"]["met"] and crit["E9.b"]["scheduled"]["met"] and not crit["E9.b"]["null"]["met"]
    assert crit["E9.c"]["met"] and crit["E9.c"]["proportion"] == pytest.approx(23 / 24)
    assert summary["verdict"] == "partially supported"


def test_level_t_record():
    """A short level T run (2 seeds per kind): every world carries the (Ec. 29) decision of its own fit and threshold,
    the threshold is max(toy null, surrogate q95, linearity), and with fewer than 20 worlds the verdict is inconclusive."""
    record = run_e9(None, toy_seeds=range(93000, 93002), surrogates=20, levels=("T",))
    level = record["T"]
    assert len(level["worlds"]) == 6
    for world in level["worlds"]:
        assert world["finished"]
        assert world["null_threshold"] >= NULL_THRESHOLD
        assert world["threshold"] == max(world["null_threshold"], LINEAR_THRESHOLD)
        fit = {"coherence": world["coherence"], "ci": tuple(world["ci"]), "ci_at_edge": world["ci_at_edge"]}
        assert world["read"] == reading_rule(fit, world["null_threshold"])
        assert world["two_pole"]["slow_lower_bound"] <= world["two_pole"]["tau_slow"]
    assert [w["read"] for w in level["worlds"] if w["kind"] == "always"] == [True, True]
    assert not any(w["read"] for w in level["worlds"] if w["kind"] != "always")
    assert level["verdict"] == record["verdict"] == "inconclusive"
    assert record["parameters"]["linear_threshold"] == LINEAR_THRESHOLD


@needs_data
def test_levels_p_and_c_on_the_declared_data():
    """Levels P and C apply the rule as declared and report decisions without a verdict (real data, < 1 min)."""
    record = run_e9(DATASETS, surrogates=20, levels=("P", "C"))
    cases = record["P"]["cases"]
    assert [(c["case"], c["season"]) for c in cases] == [(n, s) for _, n, s in PUBLIC_CASES]
    for case in cases:
        assert case["L"] in (672, 336, 168) and case["role"] == "read"
        if case["frequency"] is not None:
            assert set(case["coherence_by_band"]) == {"12-24 h", "1-3 d", "3-7 d", "7-28 d"}
    assert "G_eff_W_per_K" in cases[0]["frequency"]
    groups = record["C"]["groups"]
    assert [g["group"] for g in groups] == list(CAMPUS_GROUPS)
    for g in groups:
        assert g["L"] == 672
        assert g["role"] == ("read" if g["group"] in ("S", "L") else "diagnostic")
        if g["role"] == "diagnostic":
            assert g["read"] is False
        for dom in ("time", "frequency"):
            assert "slow_lower_bound" in g["two_pole"][dom]
    assert "verdict" not in record["P"] and "verdict" not in record["C"]


def test_experiment_e9_provenance_lists_tested_invariants():
    assert __provenance__["experiments"] == ["E9"]
    assert __provenance__["revision"] == "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v18.md"
    tested = {name[5:] for name in globals() if name.startswith("test_")}
    assert set(__provenance__["invariants"]) <= tested
