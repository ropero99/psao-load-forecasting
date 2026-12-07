"""Level C (the campus) read against experiments v17 (odd/tasks/campus-v17.md, S2-S4; gap list in
odd/tasks/campus-v17-audit.md). One test per gap G1..G13, named after it. The level-C readings are explicit options
that only the campus runner (`full.run_full` with dataset 'campus') passes, so the toy, the public levels and the
CU-BEMS path keep their records. Small settings only: synthetic series, fake fits or the toy campaign with a few
function evaluations; nothing here runs an experiment at pilot or declared scale."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.fit_real import PARAMETER_ORDER
from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark import full
from pi5rc_Benchmark.experiments import BASELINES, MLP_SIMPLE, REFERENCE_ARMS, regime_significance, run_forecast_experiment
from pi5rc_Benchmark.stats import holm
from pi5rc_Benchmark.toy_world import make_toy_campaign, true_parameters

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
needs_toy = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")


# --- the campus runner: which options reach which experiment ------------------------------------------------------

def _run_full_capturing(tmp_path, monkeypatch, dataset="campus", experiments=full.ORDER):
    """`run_full` with every experiment replaced by a recorder of its keyword arguments (no fit is made)."""
    seen = {}

    def recorder(name, record):
        def fn(campaign, calendar, *args, **kwargs):
            seen[name] = {"args": args, **kwargs}
            return dict(record)
        return fn

    h1 = {"h1": {"always_conditioned": "inconclusive", "scheduled": "inconclusive"}}
    monkeypatch.setattr(full, "run_e0", lambda campaign: {g: {"verdict": "gate passed" if g in "SL" else "descriptive"} for g in "SACL"})
    monkeypatch.setattr(full, "physics_seed_sensitivity", lambda *a, **k: {"above_1_percent": False, "max_over_all": 0.0})

    def forecast(campaign, calendar, mode, **kwargs):
        seen["e1" if mode == "one_step" else "e2"] = kwargs
        return dict(h1)

    monkeypatch.setattr(full, "run_forecast_experiment", forecast)
    for name, fn in (("e3", "run_e3"), ("e4", "run_e4"), ("e6", "run_e6"), ("e7", "run_e7"), ("e8", "run_e8")):
        monkeypatch.setattr(full, fn, recorder(name, {"verdict": "inconclusive"}))
    full.run_full(tmp_path, SimpleNamespace(), {}, {"seeds": [42], "repetitions": 1, "bootstrap_repetitions": 10},
                  experiments=experiments, workers=1, dataset=dataset)
    return seen


def test_G2_the_campus_runner_adds_the_simple_data_only_mlp_arm_to_e1_and_e2(tmp_path, monkeypatch):
    """S3, v17 lines 291, 325, 352, 373: E1 and E2 at level C run the simple data-only MLP beside the other arms."""
    seen = _run_full_capturing(tmp_path, monkeypatch)
    for name in ("e1", "e2"):
        assert tuple(seen[name]["baselines"]) == (*BASELINES, MLP_SIMPLE)
        assert "reference_arms" not in seen[name]  # the two reference arms stay the default of run_forecast_experiment


def test_G3_the_campus_runner_reads_the_holm_family_of_e1_and_e2_per_regime(tmp_path, monkeypatch):
    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert seen["e1"]["holm_family"] == "regime" and seen["e2"]["holm_family"] == "regime"


def test_G4_the_campus_runner_asks_e2_and_only_e2_for_the_origin_held_sensitivity(tmp_path, monkeypatch):
    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert seen["e2"]["origin_held_sensitivity"] is True and not seen["e1"].get("origin_held_sensitivity")


def test_G5_the_inputs_of_every_black_box_arm_are_written_before_the_first_fit_and_in_the_records(tmp_path, monkeypatch):
    """v17 line 325: the run record lists the inputs of every black-box arm before the first fit."""
    order = []
    original = full.write

    def spy(path, value):
        order.append(Path(path).name)
        return original(path, value)

    monkeypatch.setattr(full, "write", spy, raising=False)
    _run_full_capturing(tmp_path, monkeypatch, experiments=("e0", "e1", "e2"))
    listed = json.loads((tmp_path / full.RESULTS / "blackbox-inputs.json").read_text())
    for mode in ("one_step", "day_ahead"):
        assert set(listed[mode]) == {*BASELINES, MLP_SIMPLE}
        assert all(isinstance(v, str) and v for v in listed[mode].values())
    assert "no calendar encoding" in listed["day_ahead"][MLP_SIMPLE] and "a calendar encoding" in listed["day_ahead"]["lightgbm"]
    assert order.index("blackbox-inputs.json") < order.index("e1.json")
    e1 = json.loads((tmp_path / full.RESULTS / "e1.json").read_text())
    assert e1["blackbox_inputs"] == listed["one_step"]


def test_G1_G12_the_campus_runner_asks_e7_for_giacomini_white_and_both_reference_arms(tmp_path, monkeypatch):
    """S2, v17 lines 39, 296, 466 (G1); v17 line 480, the reference arms of E1 on the accuracy scale (G12)."""
    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert seen["e7"]["e7a_test"] == "giacomini-white"
    assert tuple(seen["e7"]["reference_arms"]) == tuple(REFERENCE_ARMS)


def test_G6_G7_G8_G9_the_campus_runner_asks_e3_for_the_v17_reading(tmp_path, monkeypatch):
    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert seen["e3"]["identifiability_rule"] == "physical"
    assert seen["e3"]["e3d_spanning_inconclusive"] is True
    assert seen["e3"]["extended_report"] is True


def test_G10_G11_the_campus_runner_asks_e4_for_the_dampings_and_the_v17_verdict(tmp_path, monkeypatch):
    from pi5rc_Benchmark.experiment_e4 import V17_QUANTITIES

    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert tuple(seen["e4"]["quantities"]) == V17_QUANTITIES
    assert seen["e4"]["invalidation_not_supported"] is True


def test_G13_the_campus_runner_asks_e8_for_the_identifiability_rule_of_e3(tmp_path, monkeypatch):
    seen = _run_full_capturing(tmp_path, monkeypatch)
    assert seen["e8"]["identifiability_rule"] == "physical" and seen["e8"]["gate"] == {"S": True, "L": True}


def test_PRESERVE_the_cu_bems_path_receives_none_of_the_level_c_options(tmp_path, monkeypatch):
    """CU-BEMS is not part of protocol v17: its runner calls stay as they were (no option of level C)."""
    seen = _run_full_capturing(tmp_path, monkeypatch, dataset="cu-bems")
    level_c = {"baselines", "holm_family", "origin_held_sensitivity", "e7a_test", "reference_arms", "identifiability_rule",
               "e3d_spanning_inconclusive", "extended_report", "quantities", "invalidation_not_supported"}
    for name, kwargs in seen.items():
        assert not level_c & set(kwargs), name
    assert not (tmp_path / full.RESULTS / "blackbox-inputs.json").exists()


# --- G3: the Holm family of E1.a / E2.a is read per regime ------------------------------------------------------

def _draws(seed=3):
    rng = np.random.default_rng(seed)
    meas = rng.uniform(5, 15, size=(48, 24))
    arms = {}
    for arm, s in (("physics", 0.1), ("persistence", 2.0), (MLP_SIMPLE, 1.0)):
        arms[arm] = {g: np.stack([meas + rng.normal(0, s, meas.shape) for _ in range(4)]) for g in "SACL"}
    c = SimpleNamespace(groups={g: np.concatenate([np.zeros(100), meas.ravel()]) for g in "SACL"})
    return arms, c, [100 + 24 * i for i in range(48)]


def test_G3_regime_significance_adjusts_holm_within_each_regime():
    """v17 line 558: five (with the MLP, six) contrasts per regime form a family; the default stays one joint family."""
    arms, c, origins = _draws()
    rows = regime_significance(arms, c, origins, "physics", ["persistence", MLP_SIMPLE], repetitions=50, family="regime")
    for regime in ("scheduled", "always_conditioned"):
        mine = [r for r in rows if r["regime"] == regime]
        assert len(mine) == 2
        np.testing.assert_allclose([r["adjusted_p"] for r in mine], holm([r["p_value"] for r in mine]))
    joint = regime_significance(arms, c, origins, "physics", ["persistence", MLP_SIMPLE], repetitions=50)
    np.testing.assert_allclose([r["adjusted_p"] for r in joint], holm([r["p_value"] for r in joint]))  # PRESERVE
    with pytest.raises(ValueError):
        regime_significance(arms, c, origins, "physics", ["persistence"], repetitions=50, family="group")


# --- G4: the origin-held temperature sensitivity of E2 ----------------------------------------------------------

WEEKS = 12
N = 24 * 7 * WEEKS
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)
TEMP = 22 + 5 * np.sin(np.arange(N) / 19.0)
TRAIN = slice(0, 24 * 7 * 8)
VAL = slice(TRAIN.stop, TRAIN.stop + 24 * 7)
TEST = slice(VAL.stop, N)
ORIGINS = [TEST.start + 24 * i for i in range(6)]
CAL = {"opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 6, "end_hour": 18},
       "terms": [{"start": "2024-01-01", "end": "2024-03-10"}], "excluded_periods": [], "holidays": []}


def _campaign():
    rng = np.random.default_rng(0)
    hour = np.arange(N) % 24
    s = np.where((hour >= 6) & (hour < 18), 11.0, 1.0) + 0.1 * (TEMP - 22) + 0.05 * rng.normal(size=N)
    return SimpleNamespace(timestamps=STAMPS, groups={g: s + i for i, g in enumerate("SACL")}, outdoor=TEMP,
                           blocks={"train": TRAIN, "validation": VAL, "test": TEST},
                           splits={"origins": {"test": [str(STAMPS[o]) for o in ORIGINS]}})


def _forecast(**extra):
    return run_forecast_experiment(_campaign(), CAL, "day_ahead", seeds=(42,), repetitions=1, schedule="nominal", reference_arms=(),
                                   fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 5}, baselines=("persistence",), bootstrap_repetitions=20, **extra)


def test_G4_the_origin_held_sensitivity_adds_a_physics_arm_on_the_same_fits_outside_the_tests():
    """v17 lines 64, 352: a sensitivity run holds the outdoor temperature of the origin hour over the horizon."""
    plain = _forecast()
    with_held = _forecast(origin_held_sensitivity=True)
    held_only = _forecast(origin_held=True)
    assert "physics_origin_held" not in plain["scores"] and "origin_held_sensitivity" not in plain  # PRESERVE
    for g in "SACL":
        np.testing.assert_array_equal(with_held["draws_by_arm"]["physics"][g], plain["draws_by_arm"]["physics"][g])
        np.testing.assert_array_equal(with_held["draws_by_arm"]["physics_origin_held"][g], held_only["draws_by_arm"]["physics"][g])
    assert not np.allclose(with_held["draws_by_arm"]["physics_origin_held"]["S"], with_held["draws_by_arm"]["physics"]["S"])
    assert "physics_origin_held" in with_held["scores"] and "physics_origin_held" in with_held["secondary"]
    assert {r["right"] for r in with_held["regime_significance"]} == {"persistence"}
    assert {r["right"] for r in with_held["significance"]} == {"persistence"}
    assert with_held["origin_held_sensitivity"]["arm"] == "physics_origin_held"
    assert with_held["h1"] == plain["h1"] and with_held["regime_significance"] == plain["regime_significance"]
    with pytest.raises(ValueError):
        _forecast(origin_held=True, origin_held_sensitivity=True)


def test_G5_blackbox_inputs_names_what_each_arm_reads():
    from pi5rc_Benchmark.experiments import blackbox_inputs

    one = blackbox_inputs((*BASELINES, MLP_SIMPLE), "one_step")
    assert set(one) == {*BASELINES, MLP_SIMPLE} and "168" in one[MLP_SIMPLE] and "target hour" in one[MLP_SIMPLE]
    assert "24 hours" in blackbox_inputs((MLP_SIMPLE,), "day_ahead")[MLP_SIMPLE]
    with pytest.raises(ValueError):
        blackbox_inputs(("profile_cubic",), "one_step")


# --- G6: the identifiability rule of E3 (physical parameters; C_m with its absolute tolerance) ------------------

def _fake_fit(theta=None, psi=(0.5, 1.0, 0.0, 0.0), success=True, at=None):
    """A fit dict with the keys `fit_real.fit_group` returns; `at` moves one parameter onto (name, 'lo'|'hi', offset)."""
    theta = np.asarray(true_parameters(1)["S"] if theta is None else theta, float)
    x = np.array([*theta, *psi], float)
    lo = np.r_[theta[:6] * 0.01, 0.0, np.nextafter(0.0, 1.0), 0.0, -5.0, -20.0]
    hi = np.r_[theta[:6] * 100.0, 100 * theta[6], np.nextafter(1.0, 0.0), 2.0, 5.0, 20.0]
    if at is not None:
        name, side, offset = at
        i = PARAMETER_ORDER.index(name)
        x[i] = (lo if side == "lo" else hi)[i] + offset
    near = np.isclose(x, lo, rtol=0.01, atol=0) | np.isclose(x, hi, rtol=0.01, atol=0)
    return {"success": success, "theta": x[:7].tolist(), "psi": x[7:].tolist(), "parameters": dict(zip(PARAMETER_ORDER, x.tolist())),
            "bounds": [lo.tolist(), hi.tolist()], "at_bound": [n for n, f in zip(PARAMETER_ORDER, near) if f], "selected_mu": 1e-3}


def test_G6_identifiability_reads_the_physical_parameters_and_the_absolute_tolerance_of_c_m():
    """v17 line 381: a fitted physical parameter (C_m, a conductance, the gain intensity) at a bound, within 1 per cent
    of the endpoint; the mass capacitance alone keeps the absolute tolerance 1e-6. The filter coefficients are not physical."""
    from pi5rc_Benchmark.diagnostics import fit_unidentifiable, identifiability, identifiability_physical, physical_at_bound

    psi_at_bound = _fake_fit(at=("c", "hi", -0.01))
    assert physical_at_bound(psi_at_bound) == [] and not fit_unidentifiable(psi_at_bound)
    assert identifiability({"S": [psi_at_bound]})["S"]["identifiable"] is False  # PRESERVE: the default rule counts any parameter
    c_m_hi = _fake_fit()["bounds"][1][5]
    c_m_near = _fake_fit(at=("c_m", "hi", -0.005 * c_m_hi))  # within 1 per cent, far beyond 1e-6
    c_m_on = _fake_fit(at=("c_m", "hi", -1e-7))
    assert physical_at_bound(c_m_near) == [] and physical_at_bound(c_m_on) == ["c_m"]
    h_ms = _fake_fit(at=("h_ms", "lo", 0.0))
    assert physical_at_bound(h_ms) == ["h_ms"] and fit_unidentifiable(h_ms)
    assert fit_unidentifiable(_fake_fit(success=False))
    ok, bad = _fake_fit(), _fake_fit(at=("h_ms", "lo", 0.0))
    out = identifiability_physical({"S": [ok, ok, bad], "L": [ok, bad], "A": [psi_at_bound, c_m_near]})
    assert out["S"]["identifiable"] and not out["L"]["identifiable"] and out["A"]["identifiable"]
    assert out["S"]["bad_fraction"] == pytest.approx(1 / 3) and out["S"]["rule"] == "physical"


# --- G7: E3.d is inconclusive when the interval spans zero ------------------------------------------------------

def test_G7_e3d_reads_inconclusive_when_its_interval_spans_zero():
    """v17 line 381: E3.d ... inconclusive when the interval spans zero."""
    from pi5rc_Benchmark.experiment_e3 import verdict

    spanning = {"adjusted_p": 0.4, "interval": [-1.0, 3.0], "p_value": 0.4}
    above = {"adjusted_p": 0.01, "interval": [1.0, 3.0], "p_value": 0.01}
    good = {"adjusted_p": 0.01, "interval": [-5.0, -1.0], "p_value": 0.01}
    assert verdict(spanning, {"A": spanning, "C": spanning}, spanning_inconclusive=True) == "inconclusive"
    assert verdict(above, {"A": above, "C": above}, spanning_inconclusive=True) == "not supported"
    assert verdict(good, {"A": good, "C": good}, spanning_inconclusive=True) == "supported"
    assert verdict(spanning, {"A": good, "C": spanning}, spanning_inconclusive=True) == "partially supported"
    assert verdict(spanning, {"A": spanning, "C": spanning}) == "not supported"  # PRESERVE: the default rule


# --- G8: the residual autocorrelation at the schedule lag of every E3 arm ---------------------------------------

def test_G8_the_residual_autocorrelation_at_the_schedule_lag_is_read_on_the_contiguous_test_windows():
    """v17 line 379 and its expected report: the residual autocorrelation at the schedule lag, per arm."""
    from pi5rc_Benchmark.diagnostics import hourly_acf
    from pi5rc_Benchmark.experiment_e3 import SCHEDULE_LAG, schedule_lag_acf

    rng = np.random.default_rng(1)
    meas = rng.uniform(5, 10, size=(10, 24))
    draws = np.stack([meas + np.sin(np.arange(24) * 2 * np.pi / 24)[None, :] + rng.normal(0, 0.1, meas.shape) for _ in range(3)])
    residual = (meas - draws.mean(axis=0)).reshape(-1)
    assert SCHEDULE_LAG == 24
    assert schedule_lag_acf(draws, meas) == pytest.approx(hourly_acf(residual, 24))
    assert schedule_lag_acf(draws[0], meas) == pytest.approx(hourly_acf((meas - draws[0]).reshape(-1), 24))  # a deterministic arm


# --- G6/G7/G8/G9 wired into run_e3 ------------------------------------------------------------------------------

@needs_toy
def test_G9_run_e3_with_the_v17_reading_reports_every_prior_arm_and_the_identifiability_of_every_arm():
    """v17 line 379: the weight selected in each fit of every arm that carries the prior; G6 for the arms of E3.c and
    E3.d; G8 the residual autocorrelation at the schedule lag; the default record keeps its keys (PRESERVE)."""
    from pi5rc_Benchmark.experiment_e3 import run_e3

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e3(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, fit_kwargs={"mu_grid": (1e-3, 1e-1), "max_nfev": 15},
                    bootstrap_repetitions=20, identifiability_rule="physical", e3d_spanning_inconclusive=True, extended_report=True)
    weights = record["prior_diagnostic"]["weight_selection_by_arm"]
    assert set(weights) == {"full", "single_damping", "aggregate"}
    assert set(weights["single_damping"]) == {"A", "C"} and set(weights["aggregate"]) == {"aggregate"}
    assert weights["aggregate"]["aggregate"]["selected"][0] in (1e-3, 1e-1)
    ident = record["identifiability"]
    assert set(ident) == {"full", "no_prior", "single_damping", "aggregate"} and ident["full"]["S"]["rule"] == "physical"
    acf = record["residual_acf_schedule_lag"]
    assert set(acf) == {"full", "no_prior", "free_head", "single_damping", "aggregate"}
    assert set(acf["full"]) == set("SACL") and set(acf["single_damping"]) == {"A", "C"} and set(acf["aggregate"]) == {"sum"}
    assert all(-1.0 <= v <= 1.0 for per in acf.values() for v in per.values())
    assert record["reading"] == {"identifiability_rule": "physical", "e3d_spanning_inconclusive": True}


# --- G10 / G11: E4 reads the two dampings and the v17 verdict ---------------------------------------------------

def test_G10_the_read_quantities_include_the_conditioned_and_the_floating_damping():
    """v17 line 404: tau, rho_c, rho_f, the conditioned and the floating damping, and C_m."""
    from pi5rc.damping import dampings
    from pi5rc.forecast import make_parameters
    from pi5rc_Benchmark.experiment_e4 import QUANTITIES, V17_QUANTITIES, movement, read_quantities

    theta = true_parameters(1)["A"]
    q = read_quantities(theta)
    kc, kf = dampings(make_parameters(theta))
    assert q["k_c"] == pytest.approx(kc) and q["k_f"] == pytest.approx(kf)
    assert V17_QUANTITIES == ("tau", "rho_c", "rho_f", "k_c", "k_f", "c_m")
    moved = movement(q, {**q, "k_f": q["k_f"] * 1.1}, V17_QUANTITIES)
    assert set(moved) == set(V17_QUANTITIES) and moved["k_f"] == pytest.approx(10.0)
    assert set(movement(q, q)) == set(QUANTITIES) == {"tau", "rho_c", "rho_f", "c_m"}  # PRESERVE


def test_G11_a_moved_read_quantity_or_a_structured_residual_is_not_supported():
    """v17 line 408: not supported when a read quantity moves beyond tolerance or the residual shows structure."""
    from pi5rc_Benchmark.experiment_e4 import verdict

    v17 = {"invalidation_not_supported": True}
    assert verdict(True, False, True, True, True, **v17) == "not supported"
    assert verdict(False, True, True, True, True, **v17) == "not supported"
    assert verdict(True, True, False, True, True, **v17) == "partially supported"
    assert verdict(True, True, True, True, True, **v17) == "supported"
    assert verdict(False, False, False, False, True, **v17) == "inconclusive"
    assert verdict(True, False, True, True, True) == "partially supported"  # PRESERVE: the default rule


@needs_toy
def test_G10_run_e4_with_the_v17_quantities_reads_the_dampings_in_e4a_and_e4pc():
    from pi5rc_Benchmark.experiment_e4 import V17_QUANTITIES, run_e4

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e4(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 10},
                    bootstrap_repetitions=20, quantities=V17_QUANTITIES, invalidation_not_supported=True)
    for rec in (record, record["nominal_schedule"]):
        assert set(rec["PC4"]["mean_movement_pct"]["A"]) == set(V17_QUANTITIES)
        assert {"k_c@+30min", "k_f@-30min"} <= set(rec["H4a"]["rows"]["C"])
        assert rec["quantities"] == list(V17_QUANTITIES)
        if not rec["H4a"]["holds"] or not rec["H4b"]["holds"]:
            assert rec["verdict"] in {"not supported", "inconclusive"}


# --- G13: E8 reads a fit under the identifiability rule of E3 ---------------------------------------------------

@needs_toy
def test_G13_an_e8_fit_at_a_physical_bound_makes_the_group_inconclusive(monkeypatch):
    """v17 lines 494: inconclusive when ... a fit failing under the identifiability rule of (Exp. E3)."""
    from pi5rc_Benchmark import experiment_e8

    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    theta = true_parameters(1)["S"]

    def fake(energy, outdoor, occupancy, blocks, *, auxiliary, seed, prior=None, **options):
        if prior is not None and prior["tau"][0] == 9.0 and np.allclose(energy, campaign.groups["L"]):
            return _fake_fit(theta, at=("c_m", "hi", -1e-7))  # the tau = 9 h variant of L leaves C_m on its bound
        return _fake_fit(theta, at=("c", "hi", -0.01))  # a filter coefficient at a bound is not a physical parameter

    monkeypatch.setattr(experiment_e8, "fit_group", fake)
    default = experiment_e8.run_e8(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, gate={"S": True, "L": True})
    assert default["groups"]["L"]["state"] == "outside" and "unidentifiable_fits" not in default["groups"]["L"]  # PRESERVE: the old rule reads the bound fit as a tau
    assert set(default) == {"groups", "verdict", "draws"}
    record = experiment_e8.run_e8(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1, gate={"S": True, "L": True},
                                  identifiability_rule="physical")
    assert record["groups"]["S"]["state"] == "within" and record["groups"]["S"]["unidentifiable_fits"] == []
    assert record["groups"]["L"]["state"] == "inconclusive" and record["groups"]["L"]["unidentifiable_fits"] == ["tau_9h"]
    assert set(record["groups"]["L"]["variants"]) == {"tau_2.5h", "tau_9h", "shares_flat", "first_80", "last_80", "central_80"}
    assert record["verdict"] == "inconclusive"
