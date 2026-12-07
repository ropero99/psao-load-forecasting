"""Identification of one group on a simulated series with known parameters (protocol v08)."""

import numpy as np

from pi5rc.fit_real import (
    BOUND_FACTORS,
    MU_GRID,
    bounds_for,
    fit_group,
    start_values,
)
from pi5rc.forecast import group_model, make_parameters
from pi5rc.loss_prior import PRIOR_V08, conductance_shares, time_constant
from pi5rc.simulate import simulate

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
AUX = 0.2


def world(n=24 * 70, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    outdoor = 28 + 4 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / (24 * 7)) + rng.normal(0, 0.3, n)
    occ = (((t % 24) >= 6) & ((t % 24) < 18) & ((t // 24) % 7 < 5)).astype(int)
    p = make_parameters(TRUE)
    sim = simulate(
        p, outdoor, occ.astype(float), occ.astype(bool), initial_mass=26.0, air_fraction=0.5,
        occupied=24.0, setback=24.0, capacity=1e6, cop_map=lambda te, plr: 3.0, auxiliary=AUX,
        dt=1.0, seed=11, noise_std=0.05,
    )
    return outdoor, occ, np.maximum(sim.energy, 0.0)


def blocks_for(n):
    train = slice(0, 24 * 50)
    val = slice(24 * 50, 24 * 60)
    return {"train": train, "validation": val}


def test_start_rule():
    """The start sums the conductances from the mean conditioned load and keeps the prior shares and tau."""
    outdoor, occ, energy = world()
    train = slice(0, 24 * 50)
    theta0 = start_values(energy[train], outdoor[train], occ[train], auxiliary=AUX)
    p = make_parameters(theta0)
    assert abs(time_constant(p) - PRIOR_V08["tau"][0]) < 1e-9
    shares = dict(zip(("h_em", "h_ms", "h_is", "h_w", "h_ve"), conductance_shares(p)))
    assert shares["h_ms"] > shares["h_is"] > shares["h_ve"] > shares["h_em"] > shares["h_w"]
    changed = energy.copy()
    changed[train.stop :] *= 50  # validation and test values must not move the start
    assert np.allclose(theta0, start_values(changed[train], outdoor[train], occ[train], auxiliary=AUX))
    lo, hi = bounds_for(theta0, np.array([0.8, 0.1, 0.0, 0.0]))
    assert np.allclose(lo[:6], BOUND_FACTORS[0] * theta0[:6]) and np.allclose(hi[:6], BOUND_FACTORS[1] * theta0[:6])


def test_fit_recovers_prediction():
    """The fit reproduces the validation energy of the simulated group within a few per cent NRMSE."""
    outdoor, occ, energy = world()
    blocks = blocks_for(len(energy))
    result = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=42, mu_grid=(1e-4, 1e-2), max_nfev=300)
    assert result["success"] or result["selected_mu"] is not None
    model = group_model(result["theta"], result["psi"], outdoor[: blocks["validation"].stop], occ[: blocks["validation"].stop], auxiliary=AUX)
    v = blocks["validation"]
    nrmse = 100 * np.sqrt(np.mean((model["energy"][v] - energy[v]) ** 2)) / energy[v].mean()
    assert nrmse < 8.0, nrmse


def test_fit_selects_mu_on_validation():
    outdoor, occ, energy = world()
    blocks = blocks_for(len(energy))
    grid = (1e-6, 1e-3)
    a = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=1337, mu_grid=grid, max_nfev=200)
    b = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=1337, mu_grid=grid, max_nfev=200)
    assert a["selected_mu"] in grid and a["selected_mu"] == b["selected_mu"]
    np.testing.assert_allclose(a["theta"], b["theta"], rtol=1e-9)
    losses = a["mu_validation_data_loss"]
    chosen = grid.index(a["selected_mu"])
    assert losses[chosen] == min(x for x in losses if x is not None)
    assert MU_GRID[0] == 1e-7 and MU_GRID[-1] == 1.0


def test_fit_with_the_spectral_term_keeps_the_band_energies_and_runs_for_eta_above_zero():
    """With eta > 0 the training block has the 672 hours the term needs and the band error stays small."""
    from pi5rc.loss_spectral import band_energies

    outdoor, occ, energy = world()
    blocks = blocks_for(len(energy))
    result = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=42, mu_grid=(1e-4,), eta=0.1, max_nfev=200)
    end = blocks["validation"].stop
    model = group_model(result["theta"], result["psi"], outdoor[:end], occ[:end], auxiliary=AUX)["energy"]
    train = blocks["train"]
    ratio = np.log(band_energies(model[train]) / band_energies(energy[train]))
    assert np.max(np.abs(ratio)) < 0.3


def test_fit_reports_each_terms_contribution():
    """The fit returns the four terms of the minimised objective; the spectral one is zero without eta."""
    outdoor, occ, energy = world()
    blocks = blocks_for(len(energy))
    result = fit_group(energy, outdoor, occ, blocks, auxiliary=AUX, seed=42, mu_grid=(1e-2,), max_nfev=200)
    terms = result["terms"]
    assert set(terms) == {"data", "physics", "prior", "spectral"}
    assert all(v >= 0 for v in terms.values()) and terms["spectral"] == 0.0
    assert terms["data"] > 0 and terms["prior"] > 0


def test_valid_none_and_all_true_reproduce_the_default_fit_bit_for_bit():
    outdoor, occ, energy = world()
    blocks = blocks_for(len(energy))
    kw = dict(auxiliary=AUX, seed=7, mu_grid=(1e-3,), max_nfev=40)
    a = fit_group(energy, outdoor, occ, blocks, **kw)
    b = fit_group(energy, outdoor, occ, blocks, valid=None, **kw)
    c = fit_group(energy, outdoor, occ, blocks, valid=np.ones(len(energy), dtype=bool), **kw)
    for other in (b, c):
        assert a["theta"] == other["theta"] and a["psi"] == other["psi"] and a["terms"] == other["terms"]
        assert a["mu_validation_data_loss"] == other["mu_validation_data_loss"]


def test_valid_all_true_start_values_are_identical():
    outdoor, occ, energy = world()
    train = slice(0, 24 * 50)
    old = start_values(energy[train], outdoor[train], occ[train], auxiliary=AUX)
    assert np.array_equal(old, start_values(energy[train], outdoor[train], occ[train], auxiliary=AUX, valid=np.ones(24 * 50, dtype=bool)))


def test_a_fit_with_an_all_false_valid_raises():
    import pytest

    outdoor, occ, energy = world()
    with pytest.raises(ValueError, match="valid"):
        fit_group(energy, outdoor, occ, blocks_for(len(energy)), auxiliary=AUX, seed=1, valid=np.zeros(len(energy), dtype=bool))
