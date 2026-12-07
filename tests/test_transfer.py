"""Invariants of pi5rc.transfer, (Ec. 26)-(Ec. 27) of r18: the conditioned transfer function of the hourly map."""

import math

import numpy as np
import pytest

from pi5rc.cop import COP_0, electrical_power_constant
from pi5rc.energy import hourly_energy
from pi5rc.forecast import make_parameters
from pi5rc.load_solve import conditioned_load
from pi5rc.step import mass_step
from pi5rc.transfer import __provenance__, frequency_response, transfer

# h_em, h_ms, h_is, h_w, h_ve, c_m, kappa
VALUES = (0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0)


def conditioned_energy(p, outdoor, *, cop0=COP_0, dt=1.0, setpoint=23.0, mass0=26.0, air_gain=0.4, mass_gain=0.6):
    """Hourly energy of the package's own conditioned map: load from the start-of-hour state, exact mass step."""
    mass, load = mass0, []
    for te in outdoor:
        load.append(conditioned_load(p, te, mass, setpoint, air_gain))
        mass = mass_step(p, mass, te, setpoint, air_gain, mass_gain, conditioned=True, dt=dt)
    load = np.array(load)
    assert np.all(load < 0), "fixture must stay in the cooling sign of A14"
    return hourly_energy(electrical_power_constant(load, cop0, 0.0), dt)


def test_transfer_matches_conditioned_map():
    """(Ec. 26): the impulse response of the package's conditioned map to the outdoor temperature is a0 at the
    impulse hour and a1 (1 - rho_c) rho_c^(j-1) j hours later, and its steady gain is G."""
    p = make_parameters(VALUES)
    tf = transfer(p)
    n, at = 240, 40
    base = np.full(n, 31.0)
    kick = base.copy()
    kick[at] += 1.0
    impulse = conditioned_energy(p, kick) - conditioned_energy(p, base)
    expected = np.zeros(n)
    expected[at] = tf["a0"]
    lags = np.arange(1, n - at)
    expected[at + 1:] = tf["a1"] * (1 - tf["rho_c"]) * tf["rho_c"] ** (lags - 1)
    np.testing.assert_allclose(impulse, expected, atol=1e-12)
    step = conditioned_energy(p, base + np.where(np.arange(n) >= at, 1.0, 0.0)) - conditioned_energy(p, base)
    assert step[-1] == pytest.approx(tf["G"], rel=1e-9)
    # a random forcing: the energy is a constant plus a0 T_e + a1 m, m_{k+1} = rho m_k + (1 - rho) T_e,k
    outdoor = 31.0 + np.random.default_rng(1).normal(0, 1.5, n)
    energy = conditioned_energy(p, outdoor)
    m = np.zeros(n)
    for k in range(1, n):
        m[k] = tf["rho_c"] * m[k - 1] + (1 - tf["rho_c"]) * outdoor[k - 1]
    rest = energy - tf["a0"] * outdoor - tf["a1"] * m
    transient = rest - rest[-1]  # the start-up mismatch of m decays as rho_c^k and leaves a constant
    np.testing.assert_allclose(transient, transient[0] * tf["rho_c"] ** np.arange(n), atol=1e-9)


def test_transfer_readings_follow_ec27():
    """(Ec. 27): tau = -dt / ln rho_c = C_m / K_c, chi = a0 / (a0 + a1), G = a0 + a1, and H(q) at zero frequency is G;
    the time step enters rho_c but not tau."""
    p = make_parameters(VALUES)
    tf = transfer(p)
    assert tf["tau"] == pytest.approx(-1.0 / math.log(tf["rho_c"]), rel=1e-12)
    assert tf["chi"] == pytest.approx(tf["a0"] / (tf["a0"] + tf["a1"]), rel=1e-12)
    assert tf["G"] == pytest.approx(tf["a0"] + tf["a1"], rel=1e-12)
    assert 0 < tf["chi"] < 1 and tf["a0"] > 0 and tf["a1"] > 0
    assert frequency_response(tf, 0.0) == pytest.approx(tf["G"], rel=1e-12)
    half = transfer(p, dt=0.5)
    assert half["tau"] == pytest.approx(tf["tau"], rel=1e-12)
    assert half["rho_c"] == pytest.approx(tf["rho_c"] ** 0.5, rel=1e-12)
    daily = frequency_response(tf, 1 / 24)
    q = np.exp(2j * np.pi / 24)
    assert daily == pytest.approx(tf["a0"] + tf["a1"] * (1 - tf["rho_c"]) / (q - tf["rho_c"]), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.25, 3.0])
def test_a2_invariance(alpha):
    """A2: under (H, Phi, C_m) -> alpha (H, Phi, C_m) with COP -> alpha COP, tau, chi and (because the energy is
    invariant) G are unchanged; with COP held at the declared COP_0, tau and chi stay and G scales with alpha."""
    p = make_parameters(VALUES)
    scaled = make_parameters([v * alpha for v in VALUES[:6]] + [VALUES[6]])
    ref = transfer(p)
    both = transfer(scaled, cop0=alpha * COP_0)
    held = transfer(scaled)
    for key in ("tau", "chi", "rho_c", "G"):
        assert both[key] == pytest.approx(ref[key], rel=1e-12)
    for key in ("tau", "chi", "rho_c"):
        assert held[key] == pytest.approx(ref[key], rel=1e-12)
    assert held["G"] == pytest.approx(alpha * ref["G"], rel=1e-12)


def test_transfer_rejects_invalid_inputs():
    p = make_parameters(VALUES)
    with pytest.raises(ValueError):
        transfer(p, cop0=0.0)
    with pytest.raises(ValueError):
        transfer(p, dt=-1.0)


def test_transfer_provenance_names_its_invariants():
    assert __provenance__["equations"] == ["26", "27"]
    assert set(__provenance__["invariants"]) == {"transfer_matches_conditioned_map", "transfer_readings_follow_ec27",
                                                 "a2_invariance"}
