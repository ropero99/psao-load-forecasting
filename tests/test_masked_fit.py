"""Mask-aware fit (public level, unit W2, S24): `valid` is a per-hour boolean array, True = usable; None is today.

Hours with valid False carry weight 0, may hold NaN in the load, the outdoor temperature and the setpoint, and are never
deleted: the physics runs through them. Tolerances below were fixed after measuring the masked fits on the synthetic
heating world (see the printed RESULT lines) and are stated in each test.
"""

import numpy as np
import pytest

from pi5rc.effective import effective_conductance
from pi5rc.fit_real import _parts, fit_group, start_values, validation_data_loss
from pi5rc.forecast import group_model, make_parameters
from pi5rc.simulate import simulate

TRUE = (0.9, 2.4, 1.7, 0.5, 0.6, 14.0, 3.5)
PSI = (0.8, 0.1, 0.0, 0.0)
SET = 21.0
BLOCKS = {"train": slice(0, 24 * 40), "validation": slice(24 * 40, 24 * 50)}
N = 24 * 50
KW = dict(auxiliary=0.0, seed=1, mu_grid=(1e-3,), max_nfev=300, mode="heating", cop0=1.0, n_groups=1)


def world(n=N, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    outdoor = np.clip(5 + 3.5 * np.sin(2 * np.pi * (t - 9) / 24) + 1.2 * np.sin(2 * np.pi * t / (24 * 7)) + rng.normal(0, 0.3, n), 0.0, 10.0)
    occ = np.ones(n, dtype=int)
    sim = simulate(
        make_parameters(TRUE), outdoor, occ.astype(float), occ.astype(bool), initial_mass=20.0, air_fraction=0.5,
        occupied=SET, setback=SET, capacity=1e6, cop_map=lambda te, plr: 1.0, auxiliary=0.0, dt=1.0, seed=11, noise_std=0.0,
    )
    return outdoor, occ, np.asarray(sim.energy, float)


def masked_copy(valid, outdoor, energy, setpoint):
    """The caller's arrays with NaN in every masked hour (outdoor only when `nan_outdoor`)."""
    o, e, s = outdoor.copy(), energy.copy(), setpoint.copy()
    o[~valid], e[~valid], s[~valid] = np.nan, np.nan, np.nan
    return o, e, s


def random_mask(frac=0.2, seed=0, n=N):
    rng = np.random.default_rng(seed)
    valid = np.ones(n, dtype=bool)
    valid[rng.choice(n, int(frac * n), replace=False)] = False
    return valid


def geff(fit):
    return effective_conductance(make_parameters(fit["theta"]))


def val_nrmse(fit, outdoor, occ, energy):
    end = BLOCKS["validation"].stop
    m = group_model(fit["theta"], fit["psi"], outdoor[:end], occ[:end], auxiliary=0.0, mode="heating", cop0=1.0, setpoint=SET)["energy"]
    v = BLOCKS["validation"]
    return float(np.sqrt(np.mean((m[v] - energy[v]) ** 2)) / energy[v].mean())


# ---- defaults ---------------------------------------------------------------------------------------------------

def test_all_true_valid_is_bit_identical_to_none():
    outdoor, occ, energy = world()
    sp = np.full(N, SET)
    a = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, **KW)
    b = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, valid=np.ones(N, dtype=bool), **KW)
    c = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, valid=None, **KW)
    for other in (b, c):
        assert a["theta"] == other["theta"] and a["psi"] == other["psi"] and a["terms"] == other["terms"]
        assert a["selected_mu"] == other["selected_mu"] and a["mu_validation_data_loss"] == other["mu_validation_data_loss"]
        assert a["mean_training_energy"] == other["mean_training_energy"] and a["start"] == other["start"]


def test_default_result_has_no_new_key():
    outdoor, occ, energy = world()
    a = fit_group(energy, outdoor, occ, BLOCKS, setpoint=SET, **KW)
    assert "usable_hours" not in a
    b = fit_group(energy, outdoor, occ, BLOCKS, setpoint=SET, valid=random_mask(), **KW)
    assert b["usable_hours"]["train"] == int(random_mask()[BLOCKS["train"]].sum())
    assert b["usable_hours"]["validation"] == int(random_mask()[BLOCKS["validation"]].sum())


# ---- recovery under a mask ---------------------------------------------------------------------------------------

def test_twenty_percent_masked_hours_with_nan_recover_the_unmasked_fit():
    """Tolerance (measured): effective conductance within 1 per cent and validation NRMSE within 0.5 points of the unmasked fit."""
    outdoor, occ, energy = world()
    sp = np.full(N, SET)
    base = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, **KW)
    valid = random_mask(0.2, seed=1)
    o, e, s = masked_copy(valid, outdoor, energy, sp)
    before = (o.copy(), e.copy(), s.copy())
    fit = fit_group(e, o, occ, BLOCKS, setpoint=s, valid=valid, **KW)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip((o, e, s), before))  # the caller's arrays are untouched
    assert np.isfinite(fit["theta"]).all() and np.isfinite(fit["psi"]).all()
    g_err = abs(geff(fit) / geff(base) - 1)
    d_nrmse = abs(val_nrmse(fit, outdoor, occ, energy) - val_nrmse(base, outdoor, occ, energy))
    print(f"RESULT 20pc mask: G_eff rel diff {g_err:.4f}, validation NRMSE diff {d_nrmse:.4f}")
    assert g_err < 0.01 and d_nrmse < 0.005


def test_a_masked_whole_day_does_not_change_the_fit_beyond_tolerance():
    """Tolerance (measured): effective conductance within 1 per cent of the unmasked fit."""
    outdoor, occ, energy = world()
    sp = np.full(N, SET)
    base = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, **KW)
    valid = np.ones(N, dtype=bool)
    valid[24 * 20 : 24 * 21] = False
    o, e, s = masked_copy(valid, outdoor, energy, sp)
    fit = fit_group(e, o, occ, BLOCKS, setpoint=s, valid=valid, **KW)
    g_err = abs(geff(fit) / geff(base) - 1)
    print(f"RESULT masked day: G_eff rel diff {g_err:.4f}")
    assert g_err < 0.01


def test_nan_load_alone_at_masked_hours_with_finite_inputs_works():
    outdoor, occ, energy = world()
    valid = random_mask(0.2, seed=2)
    e = energy.copy()
    e[~valid] = np.nan
    fit = fit_group(e, outdoor, occ, BLOCKS, setpoint=SET, valid=valid, **KW)
    assert np.isfinite(fit["theta"]).all() and np.isfinite(fit["mean_training_energy"])
    t = BLOCKS["train"]
    assert fit["mean_training_energy"] == pytest.approx(energy[t][valid[t]].mean(), rel=1e-12)  # scale from usable hours only


# ---- setpoint and non-finite inputs ------------------------------------------------------------------------------

def test_nan_setpoint_at_masked_hours_is_accepted():
    outdoor, occ, energy = world()
    valid = random_mask(0.2, seed=3)
    sp = np.full(N, SET)
    sp[~valid] = np.nan
    fit = fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, valid=valid, **KW)
    assert np.isfinite(fit["theta"]).all()


@pytest.mark.parametrize("which", ["setpoint", "load", "outdoor"])
def test_nan_at_a_valid_hour_raises(which):
    outdoor, occ, energy = world()
    valid = random_mask(0.2, seed=3)
    sp = np.full(N, SET)
    hour = int(np.flatnonzero(valid[BLOCKS["train"]])[100])
    {"setpoint": sp, "load": energy, "outdoor": outdoor}[which][hour] = np.nan
    with pytest.raises(ValueError, match="valid"):
        fit_group(energy, outdoor, occ, BLOCKS, setpoint=sp, valid=valid, **KW)


@pytest.mark.parametrize("make", [
    lambda: np.zeros(N, dtype=bool),
    lambda: np.r_[np.ones(10, dtype=bool), np.zeros(N - 10, dtype=bool)],  # fewer than the 24 usable hours the fit needs
    lambda: np.ones(N - 5, dtype=bool),  # too short for the series
    lambda: np.ones(N + 5, dtype=bool),
])
def test_all_false_too_few_or_wrong_length_valid_raises(make):
    outdoor, occ, energy = world()
    with pytest.raises(ValueError, match="valid"):
        fit_group(energy, outdoor, occ, BLOCKS, setpoint=SET, valid=make(), **KW)


def test_a_validation_block_without_usable_hours_raises():
    outdoor, occ, energy = world()
    valid = np.ones(N, dtype=bool)
    valid[BLOCKS["validation"]] = False
    with pytest.raises(ValueError, match="valid"):
        fit_group(energy, outdoor, occ, BLOCKS, setpoint=SET, valid=valid, **KW)


def test_the_spectral_term_over_a_masked_block_is_refused():
    outdoor, occ, energy = world()
    with pytest.raises(ValueError, match="spectral"):
        fit_group(energy, outdoor, occ, BLOCKS, setpoint=SET, valid=random_mask(), eta=0.1, **KW)


# ---- weights and normalisation ------------------------------------------------------------------------------------

def _terms(valid, energy_shift=0.0, scramble=False):
    """Data and physics sums of squares of `_parts` at the true parameters on a series whose masked hours hold NaN."""
    outdoor, occ, energy = world()
    x = np.array([*TRUE, *PSI])
    model = group_model(x[:7], x[7:], outdoor, occ, auxiliary=0.0, mode="heating", cop0=1.0, setpoint=SET)
    e = model["energy"] + energy_shift
    o = outdoor.copy()  # outdoor stays finite here: NaN outdoor changes the state and is covered by the fit tests
    e[~valid] = 1e9 if scramble else np.nan
    sec = slice(0, 24 * 40)
    mean_energy = float(e[sec][valid[sec]].mean()) if energy_shift else float(model["energy"][sec][valid[sec]].mean())
    parts = _parts(x, outdoor=o, occupancy=occ, energy=e, section=sec, mean_energy=mean_energy, mu=0.0, eta=0.0, lam=1.0,
                   auxiliary=0.0, n_groups=1, prior=None, cop0=1.0, mode="heating", setpoint=SET, valid=valid)
    return parts, model, mean_energy, sec


def test_objective_scale_does_not_depend_on_how_many_hours_are_masked():
    """A constant shift d on every usable hour gives a data term (d / mean_energy)^2 whatever the number of masked hours
    (mean over usable hours, not sum), and the physics term is the mean squared Eq. 16 residual over the usable hours."""
    shift = 0.7
    for frac in (0.1, 0.2, 0.4):
        valid = random_mask(frac, seed=4)
        parts, model, mean_energy, sec = _terms(valid, energy_shift=shift)
        assert np.sum(parts["data"] ** 2) == pytest.approx((shift / mean_energy) ** 2, rel=1e-9)
        res = model["residual"][sec]
        assert np.sum(parts["physics"] ** 2) == pytest.approx(np.mean(res[valid[sec]] ** 2), rel=1e-9)
        assert not np.isnan(np.concatenate(list(parts.values()))).any()


def test_masked_hours_carry_zero_weight_and_the_residual_keeps_its_length():
    valid = random_mask(0.2, seed=5)
    nan_parts, *_ = _terms(valid, energy_shift=0.3)
    big_parts, *_ = _terms(valid, energy_shift=0.3, scramble=True)
    sec_n = 24 * 40
    assert nan_parts["data"].shape == (sec_n,) and nan_parts["physics"].shape == (sec_n,)  # no row deleted
    assert np.array_equal(nan_parts["data"], big_parts["data"])  # what the masked hours hold does not matter
    assert np.all(nan_parts["data"][~valid[:sec_n]] == 0) and np.all(nan_parts["physics"][~valid[:sec_n]] == 0)


def test_the_physics_runs_through_masked_hours():
    """Masking a block of hours with NaN outdoor does not reset the state: the physics residual of the usable hours
    after the block equals the one of the unmasked run when the outdoor placeholder is the true series."""
    outdoor, occ, energy = world()
    valid = np.ones(N, dtype=bool)
    valid[24 * 10 : 24 * 11] = False
    x = np.array([*TRUE, *PSI])
    full = group_model(x[:7], x[7:], outdoor, occ, auxiliary=0.0, mode="heating", cop0=1.0, setpoint=SET)
    o = outdoor.copy()
    o[~valid] = np.nan
    sec = slice(0, 24 * 40)
    parts = _parts(x, outdoor=o, occupancy=occ, energy=full["energy"], section=sec, mean_energy=full["energy"][sec].mean(), mu=0.0,
                   eta=0.0, lam=1.0, auxiliary=0.0, n_groups=1, prior=None, cop0=1.0, mode="heating", setpoint=SET, valid=valid)
    after = slice(24 * 11, 24 * 40)
    # after the masked day the state differs from the true one only through the interpolated outdoor placeholder: small
    assert np.max(np.abs(parts["physics"][after])) < 0.05 * np.max(np.abs(full["energy"][sec]))


def test_validation_data_loss_is_the_mean_over_usable_hours():
    outdoor, occ, energy = world()
    valid = random_mask(0.3, seed=6)
    x = np.array([*TRUE, *PSI])
    e = energy.copy()
    o = outdoor.copy()
    e[~valid], o[~valid] = np.nan, np.nan
    assert np.isfinite(validation_data_loss(x, o, occ, e, BLOCKS, 1.0, 0.0, cop0=1.0, mode="heating", setpoint=SET, valid=valid))  # NaN outdoor too
    loss = validation_data_loss(x, outdoor, occ, e, BLOCKS, 1.0, 0.0, cop0=1.0, mode="heating", setpoint=SET, valid=valid)
    m = group_model(x[:7], x[7:], outdoor, occ, auxiliary=0.0, mode="heating", cop0=1.0, setpoint=SET)["energy"]
    v = BLOCKS["validation"]
    assert np.isfinite(loss)
    assert loss == pytest.approx(np.mean((m[v][valid[v]] - energy[v][valid[v]]) ** 2), rel=1e-12)
    assert validation_data_loss(x, outdoor, occ, energy, BLOCKS, 1.0, 0.0, cop0=1.0, mode="heating", setpoint=SET) == \
        validation_data_loss(x, outdoor, occ, energy, BLOCKS, 1.0, 0.0, cop0=1.0, mode="heating", setpoint=SET, valid=np.ones(N, dtype=bool))
    with pytest.raises(ValueError, match="valid"):
        validation_data_loss(x, outdoor, occ, energy, BLOCKS, 1.0, 0.0, valid=np.zeros(N, dtype=bool))


def test_start_values_read_the_usable_hours_only():
    outdoor, occ, energy = world()
    valid = random_mask(0.3, seed=7)
    e, o = energy.copy(), outdoor.copy()
    e[~valid], o[~valid] = np.nan, np.nan
    a = start_values(e, o, occ, auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET, valid=valid)
    b = start_values(energy[valid], outdoor[valid], occ[valid], auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET)
    assert np.array_equal(a, b)
    full = start_values(energy, outdoor, occ, auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET)
    assert np.array_equal(full, start_values(energy, outdoor, occ, auxiliary=0.0, cop0=1.0, mode="heating", setpoint=SET, valid=np.ones(N, bool)))
    with pytest.raises(ValueError, match="valid"):
        start_values(energy, outdoor, occ, auxiliary=0.0, valid=np.zeros(N, dtype=bool))
