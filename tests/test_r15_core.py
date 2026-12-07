"""Core objects rebound to proposal r15: constant COP, dimensionless prior, four groups."""

import inspect

import numpy as np
import pytest
from test_invariants import forcing, parameters

from pi5rc.cop import (
    COP_0,
    auxiliary_always_conditioned,
    auxiliary_from_off_hours,
    electrical_power_constant,
)
from pi5rc.damping import dampings
from pi5rc.groups import (
    EXCLUDED_CIRCUITS,
    FOUR_GROUPS,
    SCALED_BY_THREE_UPSTREAM,
    four_group_series,
    scheduled_groups,
)
from pi5rc.loss_prior import (
    PRIOR_V08,
    SHARE_NAMES,
    conductance_shares,
    dimensionless_prior_loss,
    time_constant,
)
from pi5rc.parameters import Parameters
from pi5rc.schedule import F_AIR, T_OCC
from pi5rc.simulate import simulate
from pi5rc.step import retention

TOL = 1e-10


def scaled(p, alpha):
    names = ("h_em", "h_ms", "h_is", "h_w", "h_ve", "c_m", "kappa")
    return Parameters(
        *[getattr(p, n) * alpha for n in names],
        tuple((lo * alpha, hi * alpha) for lo, hi in p.bounds),
    )


def test_constant_cop():
    """Eq. (14) of r15: doubling the load doubles P minus the auxiliary, no PLR or capacity."""
    load = np.array([-4.0, -8.0, 0.0, 12.0])
    aux = 0.3
    p1 = electrical_power_constant(load, COP_0, aux)
    p2 = electrical_power_constant(2 * load, COP_0, aux)
    np.testing.assert_allclose(p2 - aux, 2 * (p1 - aux), atol=TOL)
    assert np.all(p1 >= aux)
    names = set(inspect.signature(electrical_power_constant).parameters)
    assert not names & {"plr", "capacity", "outdoor", "cop_map"}
    for bad in (0.0, -3.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            electrical_power_constant(load, bad, aux)
    with pytest.raises(ValueError):
        electrical_power_constant(load, COP_0, -0.1)


def test_scale_with_constant_cop_is_not_a_symmetry():
    """A2 as reworded in r15: with COP fixed the energy scales with alpha; scaling COP restores it."""
    p, args, alpha = parameters(), forcing(), 3.7
    args = dict(args, cop_map=lambda te, plr: COP_0, auxiliary=0.0)
    base = simulate(p, **args)
    bigger = simulate(scaled(p, alpha), **args)
    np.testing.assert_allclose(bigger.energy, alpha * base.energy, atol=1e-9, rtol=1e-10)
    restored = simulate(scaled(p, alpha), **dict(args, cop_map=lambda te, plr: alpha * COP_0))
    np.testing.assert_allclose(restored.energy, base.energy, atol=1e-9, rtol=1e-10)


def test_dimensionless_quantities_invariant_under_scale():
    """tau and the five shares do not change under the A2 scaling of H and C_m."""
    p = parameters()
    q = scaled(p, 3.7)
    assert abs(time_constant(p) - time_constant(q)) < TOL
    np.testing.assert_allclose(conductance_shares(p), conductance_shares(q), atol=TOL)
    assert abs(conductance_shares(p).sum() - 1.0) < TOL
    assert len(SHARE_NAMES) == 5


def test_dimensionless_prior():
    """Eq. (19) of r15: zero at the centres, squared log distance in units of sigma elsewhere."""
    p = parameters()
    tau_c, tau_s = PRIOR_V08["tau"]
    shares = PRIOR_V08["shares"]
    only_tau = {"tau": (tau_c, tau_s), "shares": shares}
    # centre the prior exactly on p
    centre = {
        "tau": (time_constant(p), 0.6),
        "shares": {n: (s, 0.25) for n, s in zip(SHARE_NAMES, conductance_shares(p))},
    }
    assert dimensionless_prior_loss([p], centre) < TOL
    # move only the time constant centre by a factor e: penalty is (1 / sigma)^2
    shifted = {"tau": (time_constant(p) * np.e, 0.6), "shares": centre["shares"]}
    assert abs(dimensionless_prior_loss([p], shifted) - (1 / 0.6) ** 2) < 1e-9
    assert dimensionless_prior_loss([p], only_tau) > 0
    two = dimensionless_prior_loss([p, p], shifted)
    assert abs(two - 2 * dimensionless_prior_loss([p], shifted)) < 1e-9
    with pytest.raises(ValueError):
        dimensionless_prior_loss([], shifted)
    assert PRIOR_V08["shares"]["h_ms"] == (0.52, 0.25)


def test_retention_factors_distinct():
    """Eq. (6) to (8): K_f below K_c, both retention factors in (0, 1), floating larger."""
    p = parameters()
    kc, kf = dampings(p)
    rho_c, rho_f = retention(kc, 1.0, p.c_m), retention(kf, 1.0, p.c_m)
    assert 0 < rho_c < rho_f < 1


def test_schedule_constants_declared():
    assert T_OCC == 24.0 and F_AIR == 0.5


def test_four_groups():
    """A5 and A4: four groups, the single-phase set, the exclusion and the regime flags."""
    assert tuple(FOUR_GROUPS) == ("S", "A", "C", "L")
    assert FOUR_GROUPS["S"]["circuits"] == ("aire241administrativo",)
    assert FOUR_GROUPS["C"]["circuits"] == ("aire243clase", "252aire")
    assert len(FOUR_GROUPS["L"]["circuits"]) == 3
    assert set(SCALED_BY_THREE_UPSTREAM) == {"252aire", "aire_lb_fisica", "aire_lb_prototipado"}
    assert EXCLUDED_CIRCUITS == ("aire245clase",)
    assert scheduled_groups() == ("A", "C")
    used = [c for g in FOUR_GROUPS.values() for c in g["circuits"]]
    assert len(used) == len(set(used)) and not set(used) & set(EXCLUDED_CIRCUITS)
    series = {c: np.ones(5) for c in used + list(EXCLUDED_CIRCUITS)}
    out = four_group_series(series)
    # Plain sum of the circuits as given: the single-phase x3 is already in the exported table.
    np.testing.assert_allclose(out["C"], 1 + 1)
    np.testing.assert_allclose(out["L"], 1 + 1 + 1)
    np.testing.assert_allclose(out["S"], 1)
    np.testing.assert_allclose(out["A"], 1)
    # Distinct values per circuit prove each enters exactly once, unscaled.
    values = {c: np.full(5, 10.0**i) for i, c in enumerate(used)}
    plain = four_group_series({**values, EXCLUDED_CIRCUITS[0]: np.full(5, 99.0)})
    for name, spec in FOUR_GROUPS.items():
        np.testing.assert_allclose(plain[name], sum(values[c] for c in spec["circuits"]))
    del series["252aire"]
    with pytest.raises(ValueError):
        four_group_series(series)


def test_auxiliary_rules():
    """r15: scheduled groups use the median of the off hours; always-conditioned groups use zero."""
    energy = np.array([0.1, 0.3, 9.0, 8.0, 0.2, 0.4])
    occ = np.array([0, 0, 1, 1, 0, 0])
    assert abs(auxiliary_from_off_hours(energy, occ) - 0.25) < TOL
    assert auxiliary_always_conditioned() == 0.0
    with pytest.raises(ValueError):
        auxiliary_from_off_hours(energy, np.ones(6))
    with pytest.raises(ValueError):
        auxiliary_from_off_hours(energy, occ[:3])


def test_schedule_shift_moves_both_edges_and_conserves_the_operating_time():
    from pi5rc.schedule_perturbation import shift_schedule

    o = np.zeros(48, dtype=int)
    o[6:18] = 1  # operating 06:00 to 18:00 on the first day
    plus = shift_schedule(o, 30)
    assert plus[6] == 0.5 and plus[18] == 0.5 and plus[7] == 1.0 and plus[17] == 1.0 and plus[5] == 0.0
    minus = shift_schedule(o, -30)
    assert minus[5] == 0.5 and minus[17] == 0.5 and minus[6] == 1.0 and minus[18] == 0.0
    assert abs(plus.sum() - 12) < 1e-12 and abs(minus.sum() - 12) < 1e-12
    six = shift_schedule(o, 360)
    np.testing.assert_array_equal(six[12:24], np.ones(12))
    assert six[:12].sum() == 0 and six[24:].sum() == 0
    np.testing.assert_array_equal(shift_schedule(o, 0), o.astype(float))
    with pytest.raises(ValueError):
        shift_schedule(np.array([0, 0.5, 1]), 30)


def test_group_model_fractional_hour_counts_the_conditioned_load_in_proportion():
    from pi5rc.forecast import group_model, make_parameters
    from pi5rc.emitter import initial_emitter

    theta = (0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 0.0)
    outdoor = np.full(30, 30.0)
    full = np.zeros(30)
    full[10:20] = 1.0
    half = full.copy()
    half[10] = 0.5
    psi = initial_emitter(make_parameters(theta))
    a = group_model(theta, psi, outdoor, full, auxiliary=0.0)["energy"]
    b = group_model(theta, psi, outdoor, half, auxiliary=0.0)["energy"]
    assert b[10] > 0 and b[10] < 0.75 * a[10]
    np.testing.assert_allclose(b[11:20], a[11:20], rtol=0.3)
