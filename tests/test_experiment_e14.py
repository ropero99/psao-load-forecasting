"""E14 of protocol v23: the PSAO against stronger comparators (pi5rc_Benchmark.experiment_e14).

Fast: synthetic rows for the decision logic, and the tiny stand-in toy worlds of the E10 tests with a short tau grid,
one optimizer start and a reduced trial budget for the end-to-end record; the declared campaign never runs here."""

from __future__ import annotations

import functools
import json

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc_Benchmark import experiment_e10 as e10
from pi5rc_Benchmark import experiment_e14 as e14
from pi5rc_Benchmark import full
from pi5rc_Benchmark.stats import holm, lag1_autocorrelation, moving_block_interval, newey_west_noninferiority

from test_experiment_e10 import TINY


def _level(n_units, origins, left_offset, failed=None, seed=0, draws=3):
    """Units, PSAO rows and comparator rows; `failed` maps a comparator to the units where it failed."""
    failed = failed or {}
    rng = np.random.default_rng(seed)
    units, psao, comps = {}, {}, {}
    for i in range(n_units):
        name = f"u{i}"
        meas = 3.0 + rng.normal(0, 0.5, (origins, 24))
        left = meas + left_offset + rng.normal(0, 0.05, meas.shape)
        units[name] = {"regime": "always_conditioned", "origins": {"test": np.arange(origins)}}
        psao[name] = {"psao": {m: left for m in e14.MODES}, "ablation": {m: left + 0.1 for m in e14.MODES},
                      "meas": meas, "memory_tau": 30.0, "seconds": 1.0}
        comps[name] = {}
        for c in e14.COMPARATORS:
            ok = name not in failed.get(c, ())
            pred = meas + rng.normal(0, 0.05, meas.shape)
            if c == "lightgbm_tuned":
                pred = np.stack([meas + rng.normal(0, 0.05, meas.shape) for _ in range(draws)])
            fit = {"converged": ok, "seconds": 2.0}
            comps[name][c] = {"fit": fit, "preds": {m: pred for m in e14.MODES} if ok else None,
                              "error": None if ok else "failed", "seconds": 2.0,
                              "search": {m: {"best_params": {"num_leaves": 31}, "best_value": 5.0, "n_trials": 50}
                                         for m in e14.MODES} if c == "lightgbm_tuned" else None}
    return units, psao, comps


# holm_family_is_three_comparators_by_two_modes
def test_rows_carry_interval_lag1_newey_west_and_holm_over_three_comparators_and_two_modes():
    units, psao, comps = _level(3, 30, 0.02)
    rec = e14.level_record("T", units, psao, comps)
    rows = [r for r in rec["noninferiority"] if r["confirmatory"]]
    assert {(r["comparator"], r["mode"]) for r in rows} == {(c, m) for c in e14.COMPARATORS for m in e14.MODES}
    assert {r["contrast"] for r in rows} == {"E14.a", "E14.b", "E14.c"}
    adjusted = holm([r["p_noninferiority"] for r in rows])
    assert [r["holm_p"] for r in rows] == pytest.approx(adjusted)
    members = tuple(units)
    meas = {u: psao[u]["meas"] for u in members}
    for r in rows:
        right = {u: comps[u][r["comparator"]]["preds"][r["mode"]] for u in members}
        left = {u: psao[u]["psao"][r["mode"]] for u in members}
        d = e10.differential(left, right, meas, members)
        assert r["mean_differential"] == pytest.approx(float(d.mean()))
        assert r["interval"] == pytest.approx(moving_block_interval(d, block=7, repetitions=2000, alpha=0.05, seed=0))
        assert r["lag1_autocorrelation"] == pytest.approx(lag1_autocorrelation(d))
        assert r["newey_west_p"] == pytest.approx(newey_west_noninferiority(d, r["margin"])["p_upper"])
        assert r["newey_west_bandwidth"] == 3  # int(4 (30/100)^(2/9)) = int(3.06)
        assert r["noninferior"] == (r["holm_p"] < 0.05)


# margin_uses_the_comparator_nrmse_and_the_draw_mean
def test_e14c_margin_and_differential_average_its_draws():
    units, psao, comps = _level(2, 25, 0.0, draws=4)
    rec = e14.level_record("T", units, psao, comps)
    row = {(r["comparator"], r["mode"]): r for r in rec["noninferiority"]}[("lightgbm_tuned", "day_ahead")]
    members = tuple(units)
    meas = {u: psao[u]["meas"] for u in members}
    draws = {u: comps[u]["lightgbm_tuned"]["preds"]["day_ahead"] for u in members}
    box = e10.family_nrmse(draws, meas, members)
    m = float(np.mean(np.concatenate([meas[u].ravel() for u in members])))
    assert row["margin"] == pytest.approx(e10.noninferiority_margin(2, m, box))
    left = {u: psao[u]["psao"]["day_ahead"] for u in members}
    loss_right = sum(((draws[u] - meas[u]) ** 2).sum(axis=2).mean(axis=0) for u in members)
    loss_left = sum(((left[u] - meas[u]) ** 2).sum(axis=1) for u in members)
    assert row["mean_differential"] == pytest.approx(float((loss_left - loss_right).mean()))


def test_ablation_rows_report_the_nrmse_and_the_differential_against_the_psao():
    units, psao, comps = _level(3, 30, 0.0)
    rec = e14.level_record("T", units, psao, comps)
    rows = {(r["mode"], r["family"]): r for r in rec["ablation"]}
    members = tuple(units)
    meas = {u: psao[u]["meas"] for u in members}
    r = rows[("one_step", "pooled")]
    abl = {u: psao[u]["ablation"]["one_step"] for u in members}
    ref = {u: psao[u]["psao"]["one_step"] for u in members}
    d = e10.differential(abl, ref, meas, members)
    assert r["nrmse"] == pytest.approx(e10.family_nrmse(abl, meas, members))
    assert r["mean_differential"] == pytest.approx(float(d.mean())) and r["mean_differential"] > 0
    assert r["interval"] == pytest.approx(moving_block_interval(d, block=7, repetitions=2000, alpha=0.05, seed=0))
    assert "holm_p" not in r and "noninferior" not in r  # descriptive, no family


def test_verdict_follows_the_hypothesis_matrix_per_comparator_and_overall():
    units, psao, comps = _level(4, 40, -0.01)
    rec = e14.level_record("T", units, psao, comps)
    assert rec["verdict"]["H11"] == "supported"
    assert rec["verdict"]["per_comparator"] == {c: "supported" for c in ("E14.a", "E14.b", "E14.c")}
    units, psao, comps = _level(4, 40, 1.5)
    assert e14.level_record("T", units, psao, comps)["verdict"]["H11"] == "not supported"
    # a comparator failing in more than a quarter of the units makes the level inconclusive
    units, psao, comps = _level(4, 40, -0.01, failed={"sarimax": ("u0", "u1")})
    rec = e14.level_record("T", units, psao, comps)
    assert rec["verdict"]["H11"] == "inconclusive" and rec["comparator_failure_share"]["sarimax"] == 0.5
    assert rec["inconclusive_reasons"]["comparator_failed_over_a_quarter"] == ["sarimax"]
    # one failure in four is not over a quarter; the failed unit leaves only that comparator's contrast
    units, psao, comps = _level(4, 40, -0.01, failed={"sarimax": ("u0",)})
    rec = e14.level_record("T", units, psao, comps)
    assert rec["verdict"]["H11"] == "supported"
    row = {(r["comparator"], r["mode"]): r for r in rec["noninferiority"]}
    assert row[("sarimax", "one_step")]["origins"] == 40 and rec["scored_units"]["sarimax"] == ["u1", "u2", "u3"]
    assert rec["scored_units"]["kalman_seasonal"] == ["u0", "u1", "u2", "u3"]


def test_constants_of_the_protocol():
    assert list(e14.TOY_SEEDS) == list(range(93300, 93312))
    assert e14.BLIND == {"T": True, "P": False, "C": False}
    assert e14.CONTRAST == {"kalman_seasonal": "E14.a", "sarimax": "E14.b", "lightgbm_tuned": "E14.c"}
    assert e14.ABLATION == "assimilated_static"


# ablation_is_the_psao_without_memory
def test_e14d_is_the_psao_with_the_memory_term_removed():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e10, "_toy_module", lambda: TINY)
        unit = e10.toy_units((1,))["scheduled-1"]
    row = e14.psao_row(unit)
    load = np.asarray(unit["campaign"].groups["S"], dtype=float)
    built = asm.physics_bases(load, unit["inputs"], unit["calendar"], unit["fit_mask"])
    parts = built["bases"]["static"]
    assert set(parts) == {"calendar", "weather_direct"}  # no thermal memory term
    base = asm.base_of(parts)
    phi = asm.ar_fit(load - base, unit["fit_mask"], asm.LAGS, asm.MEAN_WINDOW)
    expected = asm.forecasts(base, load, unit["origins"]["test"], phi)
    for mode in e14.MODES:
        assert np.array_equal(row["ablation"][mode], expected[mode])
        assert not np.allclose(row["ablation"][mode], row["psao"][mode])


@pytest.fixture(scope="module")
def tiny_run():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e10, "_toy_module", lambda: TINY)
        patch.setattr(e14.e12, "_e9_toy_reading", lambda seed, kind: {"source": "stand-in", "read": kind == "always"})
        # A plumbing test: a few optimizer iterations per comparator; the fits themselves are tested in
        # test_kalman_greybox.py and test_sarimax_arm.py (the full budgets cost minutes per toy unit).
        patch.setattr(e14.sarimax_arm, "unit_arm", functools.partial(e14.sarimax_arm.unit_arm, maxiter=3))
        for name in ("seasonal_fit", "seasonal_refine", "seasonal_profile"):
            patch.setattr(e14.kg, name, functools.partial(getattr(e14.kg, name), maxiter=3))
        record = e14.run_e14("unused", toy_seeds=(1,), levels=("T",), draws=e10.draw_seeds()[:2],
                             profile_taus=asm.TAU_GRID[::30], fixed_starts=(), n_trials=2)
    return record


def test_run_e14_level_t_record_and_report(tiny_run):
    record = tiny_run
    json.dumps(record, allow_nan=False)
    level = record["levels"]["T"]
    assert set(level["units"]) == {"always-1", "scheduled-1"}
    for mode in e14.MODES:
        assert {e14.PRIMARY, e14.ABLATION, *e14.COMPARATORS} <= set(level["nrmse"][mode])
    cells = {(r["comparator"], r["mode"]) for r in level["noninferiority"] if r["confirmatory"]}
    assert cells <= {(c, m) for c in e14.COMPARATORS for m in e14.MODES}
    assert level["verdict"]["H11"] in e14.VERDICTS and record["verdict"] == level["verdict"]
    fit = level["fits"]["kalman_seasonal"]["always-1"]
    assert len(fit["starts"]) == 1 and len(fit["coefs"]) == 3
    assert level["fits"]["sarimax"]["always-1"]["loglik"] is not None
    assert level["e14c_settings"]["always-1"]["one_step"]["n_trials"] == 2
    secs = level["fitting_seconds_per_group"]
    assert set(secs) >= {e14.PRIMARY, *e14.COMPARATORS} and all(v is None or v > 0 for v in secs.values())
    tables = e14.report_rows(record)
    assert set(tables) == {"nrmse", "noninferiority", "ablation", "settings"}
    assert {"level", "mode", "arm", "pooled", "always_conditioned", "scheduled", "fitting_seconds_per_group"} <= \
        set(tables["nrmse"][0])
    if tables["noninferiority"]:
        assert {"level", "mode", "comparator", "margin", "mean_differential", "interval", "lag1_autocorrelation",
                "holm_p", "newey_west_p", "noninferior"} <= set(tables["noninferiority"][0])
    assert {"level", "mode", "nrmse", "mean_differential", "interval"} <= set(tables["ablation"][0])
    assert {"level", "unit", "mode", "settings", "validation_nrmse"} <= set(tables["settings"][0])


# full_runner_lists_e14
def test_full_runner_lists_and_dispatches_e14_with_the_declared_draws(tmp_path, monkeypatch):
    assert full.ORDER[-1] == "e14"
    calls = {}

    def fake(root, *, workers=1, draws=None):
        calls["e14"] = (root, len(draws))
        return {"experiment": "E14", "verdict": {"H11": "supported"}, "levels": {}}

    monkeypatch.setattr(full, "run_e14", fake)
    scale = {"seeds": [42, 1337], "repetitions": 2, "bootstrap_repetitions": 10}
    timing = full.run_full(tmp_path, campaign=None, calendar=None, scale=scale, experiments=("e14",),
                           results="Results/full-v23", datasets_root="DATA")
    assert calls == {"e14": ("DATA", 4)} and timing["e14"]["draws"] == 4
    assert json.loads((tmp_path / "Results/full-v23/e14.json").read_text())["verdict"] == {"H11": "supported"}
    monkeypatch.setattr(full, "run_e8", lambda *a, **k: {"experiment": "E8"})
    with pytest.warns(UserWarning, match="need the datasets root"):
        timing = full.run_full(tmp_path, campaign=None, calendar=None, scale=scale, experiments=("e8", "e14"),
                               results="Results/x")
    assert list(timing) == ["e8"]


def test_the_package_binds_proposal_r21_and_protocol_v23():
    import pi5rc

    assert pi5rc.__implementation__["revision"]["proposal"].endswith("-r21.md")
    assert pi5rc.__implementation__["revision"]["experiments"].endswith("-v23.md")
    assert pi5rc.__records__["full_v23"] == {"path": "pi5rc/Results/full-v23"}
