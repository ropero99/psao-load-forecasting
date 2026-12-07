"""T3 data-methodology diagnostic: circuit split, injectors, gap fill, phase-scale check, workflow vs naive."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc.groups import FOUR_GROUPS, SCALED_BY_THREE_UPSTREAM, four_group_series
from pi5rc_Benchmark import toy_t3 as t3

N = 24 * 7 * 6
TRAIN = slice(0, 24 * 7 * 4)
BLOCKS = {"train": TRAIN, "validation": slice(TRAIN.stop, TRAIN.stop + 48), "test": slice(TRAIN.stop + 48, N)}
PHASE = {"252aire", "aire_lb_fisica", "aire_lb_prototipado"}


def groups_fixture(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    base = 1.0 + 0.5 * np.sin(2 * np.pi * t / 24) ** 2 + 0.05 * rng.random(N)
    return {"S": 2.2 * base, "A": 0.9 * base, "C": 2.2 * base, "L": 25.0 * base}


def test_split_preserves_group_totals_and_is_deterministic():
    groups = groups_fixture()
    stored, phase = t3.split_circuits(groups, seed=3)
    assert set(stored) == {c for s in FOUR_GROUPS.values() for c in s["circuits"]}
    sums = four_group_series(stored)  # no x3 applied again: the stored values already carry it
    for g in groups:
        np.testing.assert_allclose(sums[g], groups[g], rtol=1e-9)
    assert set(phase) == PHASE and PHASE == set(SCALED_BY_THREE_UPSTREAM)
    for c in phase:
        np.testing.assert_allclose(3 * phase[c], stored[c])
    again, _ = t3.split_circuits(groups, seed=3)
    other, _ = t3.split_circuits(groups, seed=4)
    for c in stored:
        np.testing.assert_array_equal(stored[c], again[c])
    assert not np.allclose(stored["aire_lb_fisica"], other["aire_lb_fisica"])


def test_injectors_are_deterministic_by_seed_and_leave_input_untouched():
    stored, _ = t3.split_circuits(groups_fixture(), seed=1)
    snapshot = {c: v.copy() for c, v in stored.items()}
    a = t3.inject_gaps(stored, TRAIN, seed=5)
    b = t3.inject_gaps(stored, TRAIN, seed=5)
    c = t3.inject_gaps(stored, TRAIN, seed=6)
    for k in stored:
        np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(stored[k], snapshot[k])
        assert np.isnan(a[k][TRAIN]).any() and not np.isnan(a[k][TRAIN.stop:]).any()
    assert any(not np.array_equal(np.isnan(a[k]), np.isnan(c[k])) for k in stored)
    m1, r1 = t3.inject_missing_meter(stored, seed=2)
    m2, r2 = t3.inject_missing_meter(stored, seed=2)
    assert r1 == r2 and len(r1) == 1 and r1[0] not in m1 and r1[0] in FOUR_GROUPS["C"]["circuits"] + FOUR_GROUPS["L"]["circuits"]
    _, whole = t3.inject_missing_meter(stored, seed=2, whole_group=True)
    assert whole[0] in ("aire241administrativo", "aire242administrativo")


def test_fill_short_gaps_fills_only_short_interior_runs():
    x = np.arange(40, dtype=float)
    x[5:8] = np.nan       # 3 h: filled linearly
    x[10:17] = np.nan     # 7 h: left
    x[0] = np.nan         # edge: left
    y, filled = t3.fill_short_gaps(x)
    np.testing.assert_allclose(y[5:8], [5, 6, 7])
    assert np.isnan(y[10:17]).all() and np.isnan(y[0]) and filled == 3
    assert np.isnan(x[5])  # input untouched


@pytest.mark.parametrize("factor, expected", [(1.0, 1.0), (3.0, 3.0), (1 / 3, 1 / 3)])
def test_phase_check_detects_x1_x3_x9(factor, expected):
    stored, _ = t3.split_circuits(groups_fixture(), seed=1)
    name = "aire_lb_fisica"
    assert t3.detect_phase_scale(name, stored[name] * factor, TRAIN) == pytest.approx(expected)
    # x9 = the x3 applied again on stored data (ratio 3); omitted x3 = phase value alone (ratio 1/3)


def test_phase_check_returns_none_when_unexplained():
    stored, _ = t3.split_circuits(groups_fixture(), seed=1)
    assert t3.detect_phase_scale("aire_lb_fisica", stored["aire_lb_fisica"] * 1.3, TRAIN) is None  # fixture ratio 1.27 -> 1.65, between 1 and 3


def rel(series, truth):
    return float(np.abs(series[TRAIN] - truth[TRAIN]).sum() / truth[TRAIN].sum())


def test_workflow_is_identity_on_clean_circuits():
    groups = groups_fixture()
    stored, _ = t3.split_circuits(groups, seed=1)
    series, report = t3.workflow_groups(stored, BLOCKS)
    for g in groups:
        np.testing.assert_allclose(series[g], groups[g], rtol=1e-9)
        assert report[g]["status"] == "valid"


def test_workflow_beats_naive_on_gaps_and_wrong_phase_scale():
    groups = groups_fixture()
    stored, _ = t3.split_circuits(groups, seed=1)
    gapped = t3.inject_gaps(stored, TRAIN, seed=9)
    naive = t3.naive_groups(gapped)
    work, report = t3.workflow_groups(gapped, BLOCKS)
    for g in groups:
        assert report[g]["status"] == "valid"
        assert rel(work[g], groups[g]) < rel(naive[g], groups[g])
    for factor in (3.0, 1 / 3):
        bad = t3.inject_phase_scale(stored, factor)
        naive = t3.naive_groups(bad)
        work, report = t3.workflow_groups(bad, BLOCKS)
        for g in ("C", "L"):
            assert rel(work[g], groups[g]) < 0.02 < rel(naive[g], groups[g])
            assert report[g]["scale_corrections"]
        for g in ("S", "A"):
            np.testing.assert_allclose(work[g], groups[g], rtol=1e-9)


def test_missing_meter_is_flagged_invalid_and_dead_circuit_is_dropped():
    groups = groups_fixture()
    stored, _ = t3.split_circuits(groups, seed=1)
    missing = {k: v for k, v in stored.items() if k != "252aire"}
    series, report = t3.workflow_groups(missing, BLOCKS)
    assert report["C"]["status"] == "invalid_missing_meter" and "C" not in series
    assert report["L"]["status"] == "valid"
    assert "C" in t3.naive_groups(missing)  # the naive arm silently sums what is present
    rescued, rep = t3.workflow_groups(missing, BLOCKS, missing_policy="rescale")
    assert rep["C"]["status"] == "rescaled_missing_meter" and rel(rescued["C"], groups["C"]) < 0.15
    dead = dict(stored, aire_lb_quimica=np.zeros(N))
    _, report = t3.workflow_groups(dead, BLOCKS)
    assert report["L"]["status"] == "invalid_missing_meter" and "aire_lb_quimica" in report["L"]["dropped_dead"]


def test_naive_and_workflow_cover_a_missing_single_circuit_group():
    stored, _ = t3.split_circuits(groups_fixture(), seed=1)
    gone = {k: v for k, v in stored.items() if k != "aire241administrativo"}
    assert np.all(t3.naive_groups(gone)["S"] == 0)
    series, report = t3.workflow_groups(gone, BLOCKS)
    assert "S" not in series and report["S"]["status"] == "invalid_missing_meter"


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


@pytest.mark.skipif(not CALENDAR.exists() or not (DATASETS / "ee-ia-consumo-circuitos/consumo-circuitos.csv").exists(),
                    reason="the measured campaign or its calendar is not present")
def test_run_t3_reports_both_arms_without_a_verdict():
    rec = t3.run_t3(DATASETS, CALENDAR, seeds=(42,), defects=("clean", "phase_x9"), groups=("S",),
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 20})
    rows = rec["rows"]
    assert {(r["defect"], r["arm"]) for r in rows} == {(d, a) for d in ("clean", "phase_x9") for a in ("naive", "workflow")}
    for r in rows:
        assert r["group"] == "S" and r["seed"] == 42 and r["tau_true"] > 0
        assert r["rel_error"] is None or r["rel_error"] >= 0
    assert not any(k in rec for k in ("verdict", "passed", "threshold"))
