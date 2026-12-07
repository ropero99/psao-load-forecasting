"""Executable checks for the approved-map invariants under amended revision r05."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pi5rc.air_balance import air_residual
from pi5rc.cop import electrical_power, signed_power
from pi5rc.damping import dampings
from pi5rc.energy import hourly_energy
from pi5rc.groups import aggregate
from pi5rc.load_solve import conditioned_load, floating_air, solve
from pi5rc.loss_data import data_loss
from pi5rc.loss_physics import physics_loss, physics_residual
from pi5rc.loss_prior import prior_loss
from pi5rc.loss_total import total_loss
from pi5rc.mass_node import mass_derivative
from pi5rc.parameters import Parameters
from pi5rc.schedule import schedule_values
from pi5rc.schedule_perturbation import perturb_runs
from pi5rc.simulate import simulate
from pi5rc.star_node import star_temperature
from pi5rc.step import advance, driving_terms, mass_step, retention

TOL = 1e-10
BOUNDS = ((0, 100),) * 5 + ((0.01, 1000), (0, 100))


def parameters():
    return Parameters(0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0, BOUNDS)


def forcing():
    t = np.arange(144)
    return {
        "outdoor": 30 + 4 * np.sin(t / 7),
        "occupancy": ((t % 24 >= 8) & (t % 24 < 18)).astype(float),
        "conditioned": t % 7 != 0,
        "initial_mass": 26.0,
        "air_fraction": 0.4,
        "occupied": 23.0,
        "setback": 27.0,
        "capacity": 40.0,
        "cop_map": lambda te, plr: 3.0,
        "auxiliary": 0.0,
        "dt": 1.0,
        "seed": 20261001,
        "noise_std": 0.0,
        "allow_signed_equation14": True,
    }


def test_star_elimination():
    """Eq. (1): the three reconstructed branch fluxes sum to zero."""
    p = parameters()
    s = star_temperature(p, 32.0, 25.0, 23.0)
    flux = p.h_w * (32 - s) + p.h_ms * (25 - s) + p.h_is * (23 - s)
    assert abs(flux) < TOL
    assert (
        abs((p.h_w * 32 + p.h_ms * 25 + p.h_is * 23) / (p.h_w + p.h_ms + p.h_is) - s)
        < TOL
    )
    print("star_branch_imbalance_kw", flux)


def test_mass_stability():
    """Eq. (2), (9): bounded constant forcing converges to its equilibrium."""
    p = parameters()
    kc, _ = dampings(p)
    uc, _ = driving_terms(p, 30.0, 23.0, 1.2, 1.8)
    equilibrium = uc / kc
    temperatures = [100.0]
    for _ in range(1000):
        temperatures.append(
            mass_step(
                p, temperatures[-1], 30.0, 23.0, 1.2, 1.8, conditioned=True, dt=1.0
            )
        )
    assert np.all(np.diff(np.abs(np.array(temperatures) - equilibrium)) <= TOL)
    ts = star_temperature(p, 30.0, equilibrium, 23.0)
    assert abs(mass_derivative(p, 30.0, equilibrium, ts, 1.8)) < TOL
    assert abs(temperatures[-1] - equilibrium) < TOL
    print(
        "mass_equilibrium_c",
        equilibrium,
        "final_error_c",
        temperatures[-1] - equilibrium,
    )


def test_air_balance_modes():
    """Eq. (3): free air balances zero load; setpoint load absorbs the imbalance."""
    p = parameters()
    air = floating_air(p, 32.0, 25.0, 1.2)
    ts = star_temperature(p, 32.0, 25.0, air)
    assert abs(air_residual(p, ts, air, 32.0, 1.2, 0.0)) < TOL
    ts = star_temperature(p, 32.0, 25.0, 23.0)
    imbalance = air_residual(p, ts, 23.0, 32.0, 1.2, 0.0)
    assert abs(imbalance) > 0.1
    load = conditioned_load(p, 32.0, 25.0, 23.0, 1.2)
    assert abs(imbalance + load) < TOL
    print("air_floating_c", air, "conditioned_load_kw", load)


def test_load_round_trip():
    """Eqs. (3)-(4): solved load reconstructs the setpoint independently."""
    p = parameters()
    outdoor, mass, setpoint, gain = 32.0, 25.0, 23.0, 1.2
    load = conditioned_load(p, outdoor, mass, setpoint, gain)
    s = p.h_w + p.h_ms + p.h_is
    # Recover air directly from the original star and air equations.
    recovered = (
        (p.h_ve + p.h_w * p.h_is / s) * outdoor
        + p.h_ms * p.h_is / s * mass
        + gain
        + load
    ) / (p.h_ve + p.h_is - p.h_is**2 / s)
    assert abs(recovered - setpoint) < TOL
    print("round_trip_error_c", recovered - setpoint)


def test_floating_zero_load():
    """Eq. (5): floating solve returns exactly zero, not a clipped small load."""
    air, load = solve(parameters(), 32.0, 25.0, 1.2, conditioned=False)
    assert load == 0.0
    assert np.isfinite(air)
    print("floating_load_kw", load)


def test_distinct_dampings():
    """Eqs. (6)-(7): strict inequality, equality only at zero coupling."""
    p = parameters()
    kc, kf = dampings(p)
    assert 0 < kf < kc
    for name in ("h_ms", "h_is"):
        uncoupled = p.updated(**{name: 0.0})
        uc, uf = dampings(uncoupled)
        assert uc == uf
    print("dampings_kw_per_k", kc, kf, "gap", kc - kf)


def test_retention():
    """Eq. (8): retention lies in (0,1) and decreases with K dt / C."""
    values = np.array([retention(x, 1.0, 12.0) for x in (0.1, 1.0, 10.0, 100.0)])
    assert np.all((values > 0) & (values < 1))
    assert np.all(np.diff(values) < 0)
    print("retentions", values.tolist())


def test_exact_step():
    """Eqs. (8)-(11): independent analytic reference, and non-equivalent Euler."""
    p = parameters()
    kc, kf = dampings(p)
    uc, uf = driving_terms(p, 32.0, 23.0, 1.2, 1.8)
    errors = []
    for mode, k, u in ((True, kc, uc), (False, kf, uf)):
        expected = u / k + (25.0 - u / k) * np.exp(-k / p.c_m)
        actual = mass_step(p, 25.0, 32.0, 23.0, 1.2, 1.8, conditioned=mode, dt=1.0)
        errors.append(abs(expected - actual))
        assert abs(expected - actual) < TOL
        assert abs(actual - (25.0 + (u - k * 25.0) / p.c_m)) > 1e-4
    print("exact_step_errors_c", errors)


def test_schedule_conservation():
    """Eqs. (12)-(13): gain split conserves energy and schedule sets temperature."""
    o = np.array([0.0, 0.5, 1.0])
    ga, gm, ts = schedule_values(o, 3.0, 0.4, 23.0, 27.0)
    np.testing.assert_allclose(ga + gm, [0.0, 1.5, 3.0], atol=TOL)
    np.testing.assert_allclose(ts, [27.0, 25.0, 23.0], atol=TOL)
    print("schedule_total_gains_kw", (ga + gm).tolist(), "setpoints_c", ts.tolist())


def test_cop_power():
    """Amended Eq. (14): heating and cooling draw magnitude/COP plus auxiliaries.

    Both public entry points use magnitude-based PLR. Heating, zero load and
    validation of impossible COP, capacity and auxiliary inputs are preserved.
    No functional form or monotonicity is assumed for the supplied COP map.
    """
    for power_fn in (electrical_power, signed_power):
        power = power_fn(-6.0, 32.0, 20.0, lambda te, plr: 3.0, 0.5)
        assert power >= 0.0
        assert abs(power - 2.5) < TOL
        calls = []

        def cop_map(te, plr, calls=calls):
            calls.append((te, plr.copy()))
            return 3.0 + plr

        loads = np.array([-6.0, 0.0, 6.0])
        powers = power_fn(loads, 32.0, 20.0, cop_map, 0.5)
        np.testing.assert_allclose(powers, [6 / 3.3 + 0.5, 0.5, 6 / 3.3 + 0.5])
        assert len(calls) == 1
        assert calls[0][0] == 32.0
        np.testing.assert_allclose(calls[0][1], [0.3, 0.0, 0.3])
        for invalid_cop in (0.0, -3.0, np.inf, np.nan):
            with pytest.raises(ValueError, match="positive finite COP"):
                power_fn(
                    -6.0, 32.0, 20.0, lambda te, plr, cop=invalid_cop: cop, 0.5
                )
        for invalid_capacity in (0.0, -20.0, np.inf, np.nan):
            with pytest.raises(ValueError, match="Installed capacity"):
                power_fn(6.0, 32.0, invalid_capacity, lambda te, plr: 3.0, 0.5)
        for invalid_auxiliary in (-0.5, np.inf, np.nan):
            with pytest.raises(ValueError, match="Auxiliary power"):
                power_fn(6.0, 32.0, 20.0, lambda te, plr: 3.0, invalid_auxiliary)
    print(
        "cooling_load_kw", -6.0, "cop", 3.0, "auxiliary_kw", 0.5,
        "electrical_power_kw", float(power),
    )


def test_energy_units():
    """Eq. (15): kW times hours gives kWh, including non-unit durations."""
    np.testing.assert_allclose(
        hourly_energy(np.array([2.0, 4.0]), 0.5), [1.0, 2.0], atol=TOL
    )
    print("energy_kwh", hourly_energy(np.array([2.0, 4.0]), 0.5).tolist())


def test_physics_residual():
    """Eq. (16): exact balance is zero; independently perturbed gains are not."""
    p = parameters()
    kc, _ = dampings(p)
    driving = np.linspace(40.0, 60.0, 20)
    states = [25.0]
    for u in driving:
        states.append(advance(states[-1], kc, u, 1.0, p.c_m))
    zero = physics_loss(states, kc, driving, 1.0, p.c_m)
    changed = physics_loss(states, kc, driving + 1.0, 1.0, p.c_m)
    assert zero < 1e-25
    assert changed > 1e-4
    print("physics_loss_baseline_and_perturbed", zero, changed)


def test_data_loss():
    """Eq. (18): zero iff every finite prediction matches; divide by hours."""
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert data_loss(y.copy(), y) == 0.0
    for index in np.ndindex(y.shape):
        changed = y.copy()
        changed[index] += 2.0
        assert data_loss(changed, y) == 2.0
    print(
        "data_loss_single_2kwh_error",
        data_loss(y + np.array([[2.0, 0.0], [0.0, 0.0]]), y),
    )


def test_prior_standardization():
    """Eq. (19): a doubled standardised deviation quadruples the penalty."""
    prior, delta, sigma = (
        np.array([2.0, 3.0]),
        np.array([0.5, 2.0]),
        np.array([0.5, 1.0]),
    )
    one = prior_loss(prior + delta, prior, sigma)
    two = prior_loss(prior + 2 * delta, prior, sigma)
    assert one == 5.0
    assert two == 4 * one
    print("prior_penalties", one, two)


def test_total_reduction():
    """Eq. (17): zero penalty weights reduce exactly to the data term."""
    data = data_loss([1.0, 2.0], [3.0, 2.0])
    assert total_loss(data, 3.0, 4.0, lambda_=0.0, mu=0.0) == data
    print("total_without_penalties", data)


def test_parameter_bounds():
    """Eq. (20): immutable vectors and all updates honour explicit prior bounds."""
    p = parameters()
    with pytest.raises(FrozenInstanceError):
        p.c_m = 0.0
    with pytest.raises(ValueError):
        p.updated(h_em=-1.0)
    with pytest.raises(ValueError):
        p.updated(c_m=1001.0)
    assert p.updated(c_m=24.0).c_m == 24.0
    print("parameter_invalid_updates_rejected", 2)


def test_scale_invariance():
    """A2, Eqs. (4),(8)-(16): scale with PLR preserved, including nonzero residual.

    A2 explicitly scales installed capacity with thermal loads, holding PLR
    fixed even for a PLR-dependent COP map.
    """
    p, args, alpha = parameters(), forcing(), 3.7
    args["cop_map"] = lambda te, plr: 3.0 + 0.1 * plr
    baseline = simulate(p, **args)
    scaled_values = [
        getattr(p, name) * alpha
        for name in ("h_em", "h_ms", "h_is", "h_w", "h_ve", "c_m", "kappa")
    ]
    scaled = Parameters(
        *scaled_values, tuple((lo * alpha, hi * alpha) for lo, hi in p.bounds)
    )
    scaled_args = dict(
        args,
        capacity=args["capacity"] * alpha,
        cop_map=lambda te, plr: alpha * (3.0 + 0.1 * plr),
    )
    transformed = simulate(scaled, **scaled_args)
    energy_error = np.max(np.abs(transformed.energy - baseline.energy))
    # Independent states ensure this is not just comparing two identically zero residuals.
    independent = baseline.mass + 0.2 * np.sin(np.arange(len(baseline.mass)))
    kc, _ = dampings(p)
    ga, gm, ts = schedule_values(args["occupancy"], p.kappa, 0.4, 23.0, 27.0)
    uc, _ = driving_terms(p, args["outdoor"], ts, ga, gm)
    r1 = physics_residual(independent, kc, uc, 1.0, p.c_m)
    r2 = physics_residual(independent, kc * alpha, uc * alpha, 1.0, p.c_m * alpha)
    assert np.max(np.abs(r1)) > 0.01
    assert energy_error < TOL
    np.testing.assert_allclose(r1, r2, atol=TOL, rtol=0.0)
    constant_base_args = dict(args, cop_map=lambda te, plr: 3.0)
    constant_scaled_args = dict(args, cop_map=lambda te, plr: 3.0 * alpha)
    constant_error = np.max(
        np.abs(
            simulate(p, **constant_base_args).energy
            - simulate(scaled, **constant_scaled_args).energy
        )
    )
    assert constant_error < TOL
    fixed_capacity_args = dict(scaled_args, capacity=args["capacity"])
    fixed_capacity_error = np.max(
        np.abs(simulate(scaled, **fixed_capacity_args).energy - baseline.energy)
    )
    print(
        "A2_constant_COP_unchanged_capacity_error_kwh",
        constant_error,
        "A2_PLR_dependent_fixed_capacity_counterexample_kwh",
        fixed_capacity_error,
    )
    print(
        "scale_energy_max_error_kwh",
        energy_error,
        "scale_residual_max_error_c",
        np.max(np.abs(r1 - r2)),
    )


def test_group_schedules():
    """A4-A5: direct sums only, and circuits with unequal schedules are rejected."""
    data = {"a": [1.0, 2.0], "b": [3.0, 4.0]}
    schedules = {"a": [0.0, 1.0], "b": [0.0, 1.0]}
    metered = {"a": True, "b": True}
    summed = aggregate(data, schedules, directly_metered=metered)
    np.testing.assert_array_equal(summed, [4.0, 6.0])
    with pytest.raises(ValueError, match="different schedules"):
        aggregate(data, dict(schedules, b=[1.0, 0.0]), directly_metered=metered)
    with pytest.raises(ValueError, match="subtraction"):
        aggregate(data, schedules, directly_metered=dict(metered, b=False))
    print("group_sum_kwh", summed.tolist())


def test_schedule_perturbation():
    """A1: both +/-30-minute scenarios actually run with distinct forcing."""
    calls = []

    def run(o):
        calls.append(o.copy())
        args = forcing()
        args.update(
            outdoor=np.full(24, 32.0), occupancy=o, conditioned=np.ones(24, dtype=bool)
        )
        return simulate(parameters(), **args)

    runs = perturb_runs(run, [(8.0, 18.0)], np.arange(25))
    assert len(calls) == 2
    assert not np.array_equal(calls[0], calls[1])
    assert runs[-30].energy.shape == runs[30].energy.shape
    difference = np.max(np.abs(runs[-30].energy - runs[30].energy))
    assert difference > 0.01
    print("schedule_perturbation_energy_max_difference_kwh", difference)


def test_schedule_shift():
    """A shifted schedule translates both edges: half an hour moves half an hour of occupancy across the boundary."""
    from pi5rc.schedule_perturbation import hourly_schedule

    edges = np.arange(25.0)
    nominal = hourly_schedule([(8.0, 18.0)], edges, edge_shift_minutes=0)
    shifted = hourly_schedule([(8.0, 18.0)], edges, edge_shift_minutes=30)
    assert nominal[8] == 1.0 and nominal[18] == 0.0
    assert shifted[8] == 0.5 and shifted[18] == 0.5
    assert abs(nominal.sum() - shifted.sum()) < 1e-12
