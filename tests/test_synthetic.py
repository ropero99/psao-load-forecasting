"""Deterministic simulation, restricted recovery and A2's second invariance family.

Tolerances, seed and excitation are fixed here before the estimator runs.
"""

import numpy as np
from test_invariants import forcing, parameters

from pi5rc.damping import dampings
from pi5rc.fit import fit
from pi5rc.load_solve import coefficients
from pi5rc.parameters import NAMES
from pi5rc.simulate import simulate


def test_simulator_recovery():
    """Positive control: recover C_m and kappa with known conductances.

    Eqs. (1)-(20), A2: restricted recovery within relative tolerance 1e-5
    does not imply that the full conductance decomposition is identifiable.
    """
    truth, args = parameters(), forcing()
    args["noise_std"] = 0.001
    noisy = simulate(truth, **args)
    assert noisy.to_bytes() == simulate(truth, **args).to_bytes()
    assert noisy.to_bytes() != simulate(truth, **dict(args, seed=20261002)).to_bytes()
    args["noise_std"] = 0.0
    data = simulate(truth, **args)
    prior = [getattr(truth, name) for name in NAMES]

    def model(p):
        # This is a simulator identification control, not an independently
        # emitted state; lambda is explicitly zero for this recovery test.
        return simulate(p, **args).energy, np.zeros_like(data.energy)

    recovered, result = fit(
        truth.updated(c_m=18.0, kappa=2.0),
        data.energy,
        model,
        free=("c_m", "kappa"),
        fixed_scale="h_em",
        prior=prior,
        sigma=np.ones(7),
        lambda_=0.0,
        mu=0.0,
        max_nfev=300,
        tolerance=1e-12,
    )
    errors = np.abs(
        np.array([recovered.c_m / truth.c_m - 1, recovered.kappa / truth.kappa - 1])
    )
    print(
        "subset_recovery_relative_errors_cm_kappa", errors.tolist(), "nfev", result.nfev
    )
    assert result.success
    assert np.max(errors) < 1e-5


def test_simulator_a2_second_family():
    """Evidence A2's second invariance family, not full-vector recovery.

    With C_m and gain intensity fixed at truth, materially different
    conductances reproduce the trajectory, load and hourly energy to numerical
    precision. The split is not identifiable; only effective aggregates are.
    """
    truth, args = parameters(), forcing()
    args["allow_signed_equation14"] = False
    data = simulate(truth, **args)

    # All three effective conductance combinations a,b,Kc are unchanged.
    # There are five physical conductances but only three such combinations.
    a, b, _ = coefficients(truth)
    kc, _ = dampings(truth)
    ms, is_ = truth.h_ms * 1.05, truth.h_is
    s = ms * is_ / b
    w = s - ms - is_
    ve = a - w * is_ / s
    em = kc - ms * (1 - ms / s)
    alternative = truth.updated(h_ms=ms, h_is=is_, h_w=w, h_ve=ve, h_em=em)
    assert alternative.c_m == truth.c_m
    assert alternative.kappa == truth.kappa
    relative_differences = {
        name: abs(getattr(alternative, name) / getattr(truth, name) - 1)
        for name in NAMES
    }
    assert relative_differences["h_w"] > 0.25
    np.testing.assert_allclose(
        coefficients(alternative), coefficients(truth), atol=1e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        dampings(alternative), dampings(truth), atol=1e-12, rtol=0.0
    )
    transformed = simulate(alternative, **args)
    differences = {
        field: float(np.max(np.abs(getattr(transformed, field) - getattr(data, field))))
        for field in ("mass", "air", "load", "energy")
    }
    assert max(differences.values()) < 1e-10
    # Breaking the preserved aggregates must change the predictions.
    control = simulate(alternative.updated(h_w=w * 1.1), **args)
    control_difference = float(np.max(np.abs(control.energy - data.energy)))
    assert control_difference > 1e-4
    print("A2_second_family_relative_parameter_differences", relative_differences)
    print("A2_second_family_max_errors_mass_air_load_energy", differences)
    print("A2_second_family_broken_aggregate_energy_error_kwh", control_difference)
