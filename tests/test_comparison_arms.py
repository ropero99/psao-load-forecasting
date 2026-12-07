"""New arms of the toy comparison table (protocol v13, S18, S19 of the toy-gate task): the AGGREGATE HYBRID (the E3.c
aggregate 5R1C with its emitter cap plus the same bounded corrector of E7), the TRUE-PARAMETER arm (oracle, never fitted)
and the tau reading of the aggregate arms. They run inside E7 through the optional `comparison` argument of `run_e7`,
so they share the grouped hybrid's seeds, origins and fits. With the argument unset nothing changes. Tiny sizes: one
seed, one repetition, short fits."""

import inspect
import pickle
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.corrector import apply_corrector, fit_group_corrector
from pi5rc.corrector_ref import BETA, COLUMNS, HIDDEN, build_features
from pi5rc.fit_real import PARAMETER_ORDER
from pi5rc.forecast import make_parameters
from pi5rc.groups import FOUR_GROUPS
from pi5rc.loss_prior import time_constant
from pi5rc.cop import COP_0, electrical_power_constant
from pi5rc.energy import hourly_energy
from pi5rc.schedule import F_AIR, T_OCC
from pi5rc.simulate import simulate
from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark import comparison_arms
from pi5rc_Benchmark.experiment_e3 import aggregate_inputs, run_e3
from pi5rc_Benchmark.experiment_e7 import run_e7, train_physics, window_features
from pi5rc_Benchmark.experiments import declared_inputs, measured_windows
from pi5rc_Benchmark.experiments import test_origins as _test_origins
from pi5rc_Benchmark.fit_cache import cached_fit_group
from pi5rc_Benchmark.stats import nrmse
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
needs_data = pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
CAP = 0.97
FIT = {"mu_grid": (1e-3,), "max_nfev": 20}
CORR = {"max_epochs": 20}
SMALL = {"seeds": (42,), "repetitions": 1, "baselines": (), "fit_kwargs": FIT, "corrector_kwargs": CORR, "bootstrap_repetitions": 20}
GROUPS = ("S", "A", "C", "L")


@pytest.fixture(scope="module")
def world():
    campaign, truth = make_toy_campaign(DATASETS, CALENDAR, variant="T0b")
    return campaign, truth, load_calendar(CALENDAR)


@pytest.fixture(scope="module")
def records(world):
    campaign, truth, calendar = world
    base = run_e7(campaign, calendar, **SMALL)
    extra = run_e7(campaign, calendar, comparison={"truth": truth["parameters"], "aggregate_a_cap": CAP}, **SMALL)
    return base, extra


# --- the default: nothing changes -------------------------------------------------------------------------------------

def test_the_comparison_argument_defaults_to_none_and_a_default_run_has_no_comparison_block(records):
    assert inspect.signature(run_e7).parameters["comparison"].default is None
    base, _ = records
    assert "comparison" not in base


@needs_data
def test_enabling_the_comparison_leaves_every_existing_arm_and_statistic_bit_identical(records):
    base, extra = records
    assert set(base["draws_by_arm"]) == set(extra["draws_by_arm"])
    for arm, per_group in base["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, extra["draws_by_arm"][arm][g])
    for key in ("scores", "per_group", "verdict", "contrasts", "contrasts_by_group", "regimes", "gain_pp", "H7a", "H7b", "origins", "draws"):
        assert base[key] == extra[key]
    assert "comparison" in extra


def test_a_comparison_without_the_true_parameters_is_refused():
    with pytest.raises(ValueError, match="truth"):
        run_e7(None, None, comparison={}, **SMALL)


# --- aggregate physics: the same fit and cap as E3.c ------------------------------------------------------------------

@needs_data
def test_the_aggregate_physics_arm_is_the_e3c_aggregate_arm_with_the_same_cap(world, records):
    campaign, _, calendar = world
    _, extra = records
    e3 = run_e3(campaign, calendar, aggregate_a_cap=CAP, seeds=(42,), repetitions=1, fit_kwargs=FIT, bootstrap_repetitions=20)
    block = extra["comparison"]
    np.testing.assert_array_equal(block["draws"]["aggregate_physics"], e3["draws_by_arm"]["aggregate"])
    assert block["aggregate_a_cap"] == CAP and all(a <= CAP + 1e-12 for a in block["aggregate_a_fitted"])


# --- aggregate hybrid: the same bounded corrector ---------------------------------------------------------------------

@needs_data
def test_the_aggregate_hybrid_is_the_same_corrector_trained_on_the_aggregate_series(world, records):
    campaign, _, calendar = world
    _, extra = records
    inputs = declared_inputs(campaign, calendar, "alternative")
    series, occupancy, auxiliary = aggregate_inputs(campaign, inputs)
    seed = extra["draws"][0]["effective_seed"]
    end = campaign.blocks["validation"].stop
    fit = cached_fit_group(series, campaign.outdoor, occupancy, campaign.blocks, auxiliary=auxiliary, seed=seed, n_groups=1, a_max=CAP, **FIT)
    run = train_physics(fit["theta"], fit["psi"], campaign, occupancy, auxiliary, end)
    x = build_features(campaign.timestamps[:end], campaign.outdoor[:end], occupancy[:end], run)
    corrector = fit_group_corrector(run["energy"], np.asarray(series, float)[:end], x, campaign.blocks, seed=seed, **CORR)
    expected = []
    for o in extra["origins"]:
        xw, ew = window_features(fit["theta"], fit["psi"], campaign, occupancy, auxiliary, o)
        expected.append(apply_corrector(corrector, xw, ew))
    block = extra["comparison"]
    np.testing.assert_array_equal(block["draws"]["aggregate_hybrid"][0], np.array(expected))
    info = block["aggregate_hybrid"]
    assert info["bound_s"] == pytest.approx(BETA * float(np.asarray(series)[campaign.blocks["train"]].mean()))
    assert info["gate_kept_fraction"] == float(corrector["kept"])
    # the correction never leaves the bound, and without the gate the hybrid is the physics
    gap = np.abs(block["draws"]["aggregate_hybrid"] - block["draws"]["aggregate_physics"])
    assert gap.max() <= info["bound_s"] + 1e-9
    if not corrector["kept"]:
        np.testing.assert_array_equal(block["draws"]["aggregate_hybrid"], block["draws"]["aggregate_physics"])


# --- scoring: the same origins and the same NRMSE definition on the summed series ----------------------------------------

@needs_data
def test_every_arm_is_scored_on_the_summed_series_with_the_same_origins_and_definition(world, records):
    campaign, _, _ = world
    _, extra = records
    block = extra["comparison"]
    origins = extra["origins"]
    meas_sum = sum(measured_windows(campaign.groups[g], origins) for g in GROUPS)
    assert block["origins"] == origins
    expected = {
        "physics_grouped": sum(extra["draws_by_arm"]["physics"][g] for g in GROUPS),
        "hybrid_grouped": sum(extra["draws_by_arm"]["hybrid"][g] for g in GROUPS),
        "physics_aggregate": block["draws"]["aggregate_physics"],
        "hybrid_aggregate": block["draws"]["aggregate_hybrid"],
        "true_parameter": block["draws"]["true_parameter_sum"],
    }
    assert set(block["nrmse_summed"]) == set(expected)
    for name, draws in expected.items():
        assert block["nrmse_summed"][name] == pytest.approx(float(np.mean([nrmse(d, meas_sum) for d in draws])))
    assert "summed" in block["summed_series_definition"] and "NRMSE" in block["summed_series_definition"]


@needs_data
def test_the_grouped_versus_aggregate_hybrid_contrast_records_gain_margin_and_the_direction(records):
    _, extra = records
    c = extra["comparison"]["contrast_grouped_vs_aggregate_hybrid"]
    nr = extra["comparison"]["nrmse_summed"]
    assert c["gain_pp"] == pytest.approx(nr["hybrid_aggregate"] - nr["hybrid_grouped"]) and c["margin_pp"] == 1.0
    assert {"mean_differential", "statistic", "p_value", "interval"} <= set(c)
    assert "grouped hybrid" in c["direction"] and "lower" in c["direction"]


# --- true-parameter arm --------------------------------------------------------------------------------------------------

@needs_data
def test_the_true_parameter_arm_runs_the_balance_with_the_generating_parameters_without_any_fit(world, records):
    campaign, truth, calendar = world
    _, extra = records
    inputs = declared_inputs(campaign, calendar, "alternative")
    for g in GROUPS:  # independent recomputation of one window per group with the generator's own balance
        theta = np.asarray(truth["parameters"][g], float)
        o = extra["origins"][10]
        occ = np.asarray(inputs["occupancy"][g], float)[o - 168 : o + 24]
        sim = simulate(make_parameters(theta), campaign.outdoor[o - 168 : o + 24], occ, occ.astype(bool), initial_mass=float(campaign.outdoor[o - 168]),
                       air_fraction=F_AIR, occupied=T_OCC, setback=T_OCC, capacity=1e9, cop_map=lambda te, plr: COP_0, auxiliary=inputs["auxiliary"][g],
                       dt=1.0, seed=0, noise_std=0.0)
        energy = hourly_energy(electrical_power_constant(sim.load * np.minimum(occ, 1.0), COP_0, inputs["auxiliary"][g]), 1.0)[168:]
        np.testing.assert_allclose(extra["comparison"]["draws"]["true_parameter"][g][0][10], energy, rtol=1e-12, atol=1e-12)
    arm = extra["comparison"]["true_parameter"]
    assert arm["identified_parameters"] == 0 and arm["trainable_parameters"] == 0 and arm["fitted"] is False
    assert arm["tau_relative_error"] == {g: 0.0 for g in GROUPS}
    assert set(arm["scores"]) == {"group", "regime", "pooled"} and np.isfinite(arm["scores"]["pooled"])
    assert "emitter" in arm["convention"] and "simulate" in arm["convention"]


@needs_data
def test_the_true_parameter_arm_sits_at_the_noise_floor_in_the_clean_world():
    """In T0a (the exact 5R1C plus 3 % + 0.01 kWh noise) the oracle with the true parameters is limited by the noise alone,
    in every group: a real upper bound, not a fitted model. No fit is run here."""
    campaign, truth = make_toy_campaign(DATASETS, CALENDAR, variant="T0a")
    inputs = declared_inputs(campaign, load_calendar(CALENDAR), "alternative")
    origins = _test_origins(campaign)
    forecast = comparison_arms.true_parameter_forecasts(campaign, inputs, truth["parameters"], origins)
    for g in GROUPS:
        assert nrmse(forecast[g], measured_windows(campaign.groups[g], origins)) < 6.0, g


@needs_data
def test_the_true_parameter_arm_is_the_same_for_every_draw(world):
    campaign, truth, calendar = world
    record = run_e7(campaign, calendar, comparison={"truth": truth["parameters"], "aggregate_a_cap": CAP}, **{**SMALL, "seeds": (42, 1337), "corrector_kwargs": {"max_epochs": 5}})
    for g in GROUPS:
        draws = record["comparison"]["draws"]["true_parameter"][g]
        np.testing.assert_array_equal(draws[0], draws[1])


# --- tau readings --------------------------------------------------------------------------------------------------------

@needs_data
def test_the_grouped_tau_error_is_read_against_the_true_tau_of_each_group(world, records):
    campaign, truth, _ = world
    _, extra = records
    for g in GROUPS:
        true = float(time_constant(make_parameters(truth["parameters"][g])))
        row = extra["comparison"]["tau"]["grouped"][g]
        assert row["tau_true"] == pytest.approx(true)
        assert row["relative_error"] == pytest.approx(abs(row["tau_hat"] - true) / true)


@needs_data
def test_the_aggregate_tau_is_a_diagnostic_against_the_energy_weighted_mean_of_the_true_taus(world, records):
    campaign, truth, _ = world
    _, extra = records
    train = campaign.blocks["train"]
    weights = {g: float(np.asarray(campaign.groups[g])[train].mean()) for g in GROUPS}
    true = {g: float(time_constant(make_parameters(truth["parameters"][g]))) for g in GROUPS}
    expected = sum(weights[g] * true[g] for g in GROUPS) / sum(weights.values())
    row = extra["comparison"]["tau"]["aggregate"]
    assert row["tau_true_energy_weighted"] == pytest.approx(expected)
    assert row["weights_kwh"] == pytest.approx(weights)
    assert row["relative_error"] == pytest.approx(abs(row["tau_hat"] - expected) / expected)
    assert row["diagnostic"] is True
    assert "energy-weighted" in row["convention"] and "training block" in row["convention"] and "diagnostic" in row["convention"]
    assert 0 < row["tau_hat"] < 1e4


# --- parameter counts ------------------------------------------------------------------------------------------------------

@needs_data
def test_the_parameter_counts_use_parameter_order_and_the_corrector_architecture(records):
    _, extra = records
    counts = extra["comparison"]["parameter_counts"]
    sizes = [len(COLUMNS), *HIDDEN, 1]
    assert counts["physics_identified_per_group"] == len(PARAMETER_ORDER) == 11
    assert counts["corrector_trainable_per_group"] == sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    assert counts["groups"] == len(FOUR_GROUPS) and counts["aggregate_groups"] == 1
    assert comparison_arms.corrector_parameter_count() == counts["corrector_trainable_per_group"]


def test_the_run_context_with_the_comparison_stays_picklable_for_the_spawn_pool(world):
    _, truth, _ = world
    pickle.dumps({"comparison": {"truth": truth["parameters"], "aggregate_a_cap": CAP}})
