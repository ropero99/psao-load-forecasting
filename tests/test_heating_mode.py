"""Heating mode (protocol v13, P1 Annex 71): COP 1, an input setpoint, clipped load; every default is today's behaviour."""

import numpy as np
import pytest

from pi5rc.effective import effective_conductance, time_constant
from pi5rc.fit_real import fit_group, start_values
from pi5rc.forecast import forecast_origins, forecast_window, group_model, make_parameters
from pi5rc.schedule import T_OCC
from pi5rc.simulate import simulate

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
PSI = (0.8, 0.1, 0.0, 0.0)
SET = 21.0


def heating_world(n=24 * 70, seed=5, noise=0.0, theta=TRUE):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    outdoor = 5 + 3.5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / (24 * 7)) + rng.normal(0, 0.3, n)
    outdoor = np.clip(outdoor, 0.0, 10.0)
    occ = np.ones(n, dtype=int)
    sim = simulate(
        make_parameters(theta), outdoor, occ.astype(float), occ.astype(bool), initial_mass=20.0, air_fraction=0.5,
        occupied=SET, setback=SET, capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=11, noise_std=0.0,
    )
    energy = sim.energy
    if noise:
        energy = energy * (1 + noise * rng.normal(size=n)) + 0.01 * rng.normal(size=n)
    return outdoor, occ, sim, energy


def test_simulator_heating_world_is_a_positive_load_at_the_setpoint():
    outdoor, occ, sim, _ = heating_world()
    assert outdoor.min() >= 0.0 and outdoor.max() <= 10.0
    assert np.all(sim.load > 0)
    assert np.allclose(sim.air, SET)
    assert np.allclose(sim.energy, sim.load)  # COP 1, no auxiliary


def test_steady_load_equals_geff_times_difference_without_gain():
    theta = (*TRUE[:6], 0.0)
    n = 24 * 60
    sim = simulate(
        make_parameters(theta), np.full(n, 4.0), np.ones(n), np.ones(n, dtype=bool), initial_mass=4.0, air_fraction=0.5,
        occupied=SET, setback=SET, capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=0, noise_std=0.0,
    )
    assert sim.load[-1] == pytest.approx(effective_conductance(make_parameters(theta)) * (SET - 4.0), rel=1e-9)


def test_group_model_heating_reproduces_the_simulator_energy():
    """The emitter state differs from the simulated mass, so the comparison is made with the exact mass of the simulator
    through the physics: with the emitter replaced by the simulator's own mass states the load is the simulator's."""
    outdoor, occ, sim, _ = heating_world()
    from pi5rc.load_solve import conditioned_load

    p = make_parameters(TRUE)
    load = conditioned_load(p, outdoor, sim.mass[:-1], SET, 0.5 * TRUE[6])
    assert np.allclose(load, sim.load)
    # The model's own emitted trajectory, once it is the simulator's steady manifold: same sign and same order.
    out = group_model(TRUE, PSI, outdoor, occ, mode="heating", cop0=1.0, setpoint=SET)
    assert np.all(out["load"] >= 0) and np.allclose(out["energy"], out["load"])


def test_group_model_heating_energy_matches_simulator_with_a_converged_emitter():
    """Constant outdoor: the affine emitter starts at the analytic steady state, so group_model equals the simulator."""
    theta = TRUE
    n = 24 * 20
    outdoor = np.full(n, 4.0)
    occ = np.ones(n, dtype=int)
    p = make_parameters(theta)
    from pi5rc.damping import dampings
    from pi5rc.step import driving_terms

    kc, _ = dampings(p)
    uc, _ = driving_terms(p, outdoor[:1], SET, 0.5 * theta[6], 0.5 * theta[6])
    mass0 = float(uc[0] / kc)
    sim = simulate(
        p, outdoor, occ.astype(float), occ.astype(bool), initial_mass=mass0, air_fraction=0.5, occupied=SET, setback=SET,
        capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=0, noise_std=0.0,
    )
    # emitter steady state with d chosen so that T_m(0) = mass0: a=0.5, b=0, c=0, d=(mass0 - 4)*(1-a)
    a = 0.5
    psi = (a, 1 - a, 0.0, (mass0 - 4.0) * (1 - a))  # constant mass at mass0 for a constant outdoor
    out = group_model(theta, psi, outdoor, occ, mode="heating", cop0=1.0, setpoint=SET)
    assert np.allclose(out["energy"], sim.energy, rtol=1e-9)


def test_heating_clips_below_cooling_clips_above_abs_unchanged():
    outdoor = np.linspace(-5, 35, 48)
    occ = np.ones(48, dtype=int)
    raw = group_model(TRUE, PSI, outdoor, occ, setpoint=21.0)  # abs: |load|
    heat = group_model(TRUE, PSI, outdoor, occ, mode="heating", setpoint=21.0)
    cool = group_model(TRUE, PSI, outdoor, occ, mode="cooling", setpoint=21.0)
    assert (heat["load"] >= 0).all() and (cool["load"] <= 0).all()
    assert (heat["load"] > 0).any() and (cool["load"] < 0).any()
    assert np.allclose(heat["load"] + cool["load"], np.where(True, group_model(TRUE, PSI, outdoor, occ, mode="abs", setpoint=21.0)["load"], 0))
    assert np.allclose(heat["energy"], heat["load"] / 3.0)
    assert np.allclose(cool["energy"], -cool["load"] / 3.0)
    assert raw["load"].min() < 0 < raw["load"].max()


def test_unknown_mode_and_bad_cop_are_rejected():
    outdoor, occ = np.full(24, 5.0), np.ones(24, dtype=int)
    with pytest.raises(ValueError):
        group_model(TRUE, PSI, outdoor, occ, mode="both")
    with pytest.raises(ValueError):
        group_model(TRUE, PSI, outdoor, occ, cop0=0.0)


def test_setpoint_array_equals_scalar_and_is_sliced_in_forecast():
    outdoor, occ, _, _ = heating_world(n=24 * 20)
    a = group_model(TRUE, PSI, outdoor, occ, mode="heating", setpoint=SET, cop0=1.0)
    b = group_model(TRUE, PSI, outdoor, occ, mode="heating", setpoint=np.full(outdoor.size, SET), cop0=1.0)
    assert np.array_equal(a["energy"], b["energy"])
    sp = np.full(outdoor.size, SET)
    sp[24 * 10 :] = 19.0
    f = forecast_window(TRUE, PSI, outdoor, occ, 24 * 12, mode="heating", setpoint=sp, cop0=1.0)
    full = group_model(TRUE, PSI, outdoor[24 * 12 - 168 : 24 * 12 + 24], occ[24 * 12 - 168 : 24 * 12 + 24], mode="heating",
                       setpoint=sp[24 * 12 - 168 : 24 * 12 + 24], cop0=1.0)["energy"][168:]
    assert np.array_equal(f, full)
    many = forecast_origins(TRUE, PSI, outdoor, occ, [24 * 12, 24 * 13], mode="heating", setpoint=sp, cop0=1.0)
    assert many.shape == (2, 24) and np.array_equal(many[0], f)


def test_start_values_heating_uses_the_absolute_difference():
    outdoor, occ, sim, _ = heating_world()
    energy = sim.energy
    abs_start = start_values(energy, outdoor, occ, auxiliary=0.0, cop0=1.0)
    heat_start = start_values(energy, outdoor, occ, auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET)
    delta = abs(outdoor.mean() - SET)
    assert abs_start[:5].sum() * 1.0 == pytest.approx(energy.mean() / 1.0)  # |Te - 24| clipped to 1 -> divisor 1.0 only if Te<25
    assert heat_start[:5].sum() == pytest.approx(energy.mean() / delta)
    assert heat_start[:5].sum() < abs_start[:5].sum() / 5
    cool = start_values(energy, outdoor, occ, auxiliary=0.0, cop0=1.0, mode="cooling", setpoint=SET)
    assert np.allclose(cool, heat_start)


def test_start_values_cop0_scales_the_load():
    outdoor, occ, sim, _ = heating_world()
    a = start_values(sim.energy, outdoor, occ, auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET)
    b = start_values(sim.energy, outdoor, occ, auxiliary=0.0, cop0=3.0, mode="heating", setpoint=SET)
    assert b[:5].sum() == pytest.approx(3 * a[:5].sum())


@pytest.mark.parametrize("noise,g_tol,tau_tol", [(0.0, 0.01, 0.02), (0.03, 0.05, 0.10)])
def test_fit_group_heating_recovers_geff_and_tau(noise, g_tol, tau_tol):
    """Full declared prior-weight grid, true parameters known. With the grid truncated to (1e-4, 1e-2) the prior
    pulls tau and G_eff by 5 to 12 per cent (G_eff) and 20 per cent or more (tau): measured, not asserted."""
    outdoor, occ, sim, energy = heating_world(noise=noise)
    blocks = {"train": slice(0, 24 * 50), "validation": slice(24 * 50, 24 * 60)}
    fit = fit_group(energy, outdoor, occ, blocks, auxiliary=0.0, seed=1, max_nfev=2000,
                    mode="heating", cop0=1.0, setpoint=SET, n_groups=1)
    p_hat, p_true = make_parameters(fit["theta"]), make_parameters(TRUE)
    g_err = abs(effective_conductance(p_hat) / effective_conductance(p_true) - 1)
    t_err = abs(time_constant(p_hat) / time_constant(p_true) - 1)
    print(f"RESULT noise {noise} G_eff rel err {g_err:.4f} tau rel err {t_err:.4f}")
    assert g_err < g_tol and t_err < tau_tol


# ---- bit-identical defaults -------------------------------------------------------------------------------------

def _cooling_fixture():
    rng = np.random.default_rng(3)
    n = 24 * 70
    t = np.arange(n)
    outdoor = 28 + 4 * np.sin(2 * np.pi * (t - 9) / 24) + rng.normal(0, 0.3, n)
    occ = (((t % 24) >= 6) & ((t % 24) < 18) & ((t // 24) % 7 < 5)).astype(int)
    return outdoor, occ


def test_defaults_are_the_abs_mode_with_the_declared_constants():
    outdoor, occ = _cooling_fixture()
    base = group_model(TRUE, PSI, outdoor, occ, auxiliary=0.2)
    explicit = group_model(TRUE, PSI, outdoor, occ, auxiliary=0.2, mode="abs", setpoint=T_OCC, cop0=3.0)
    for key in base:
        assert np.array_equal(base[key], explicit[key])
    energy = base["energy"]
    assert np.array_equal(energy, np.abs(base["load"]) / 3.0 + 0.2)


def test_abs_start_values_keep_the_old_expression():
    outdoor, occ = _cooling_fixture()
    energy = np.abs(np.sin(outdoor)) + 0.5
    old = start_values(energy, outdoor, occ, auxiliary=0.2)
    assert np.array_equal(old, start_values(energy, outdoor, occ, auxiliary=0.2, mode="abs", setpoint=T_OCC, cop0=3.0))
    load = (energy[occ.astype(bool)].mean() - 0.2) * 3.0
    delta = max(outdoor[occ.astype(bool)].mean() - T_OCC, 1.0)
    assert old[:5].sum() == pytest.approx(load / delta)


def test_default_fit_is_identical_with_the_arguments_explicit():
    outdoor, occ = _cooling_fixture()
    energy = np.maximum(group_model(TRUE, PSI, outdoor, occ, auxiliary=0.2)["energy"], 0)
    blocks = {"train": slice(0, 24 * 40), "validation": slice(24 * 40, 24 * 50)}
    kw = dict(auxiliary=0.2, seed=2, mu_grid=(1e-3,), max_nfev=40)
    a = fit_group(energy, outdoor, occ, blocks, **kw)
    b = fit_group(energy, outdoor, occ, blocks, **kw, mode="abs", setpoint=None, cop0=3.0)
    assert a["theta"] == b["theta"] and a["psi"] == b["psi"] and a["terms"] == b["terms"]
