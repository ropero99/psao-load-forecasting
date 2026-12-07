"""Level 4 - audit. Historical defect evidence and adopted resolutions.

Every test sweeps SWEEP_SIZE independent configurations and reports the rate. A
finding declared `theorem` must hold in all of them; one declared `tendency`
must match its declared rate and is never asserted as a law.
"""

from __future__ import annotations

from findings import FINDINGS
from sweep import SWEEP_SIZE, sweep


def test_every_finding_declares_a_remedy() -> None:
    """Every finding retains its correction, whether proposed or adopted."""
    for finding in FINDINGS:
        assert finding["remedy"].strip(), f"{finding['id']} has no remedy"
        if finding.get("remedy_in_prose") is True:
            # A prose remedy rewrites text that carries no tag, so it names no
            # equation; naming one as well would contradict the declaration.
            assert not finding.get("remedy_equations"), (
                f"{finding['id']} declares a prose remedy and remedy equations"
            )
        else:
            assert finding["remedy_equations"], (
                f"{finding['id']} does not say what it changes"
            )
        assert finding["becomes_invariant"], (
            f"{finding['id']} names no invariant to become"
        )
        assert finding["adoption"]["absent"], f"{finding['id']} has no adoption marker"
        assert finding["status"] in {"theorem", "tendency"}
        assert finding["kind"] in {
            "ill-formed",
            "underspecified",
            "missing-complement",
            "overstated-claim",
            "ill-posed-objective",
            "loose-constant",
        }


# One test_finding_<id> per declared finding, measuring the defect over sweep().


import numpy as np
from test_invariants import forcing

from pi5rc.cop import signed_power
from pi5rc.damping import dampings
from pi5rc.load_solve import coefficients
from pi5rc.simulate import simulate


def equivalent_conductances(p):
    """Construct a different physical vector with the same effective network."""
    a, b, _ = coefficients(p)
    kc, _ = dampings(p)
    ms, is_ = p.h_ms * 1.01, p.h_is
    s = ms * is_ / b
    w = s - ms - is_
    return p.updated(h_ms=ms, h_w=w, h_ve=a - w * is_ / s, h_em=kc - ms * (1 - ms / s))


def test_finding_cooling_sign():
    """Pre-r05 Eq. (14) fails on 200/200 cases; the live r05 readout resolves it.

    Reconstruct the archived formula here, never through the live module.
    The historical theorem and its rate survive adoption of the correction.
    """
    negative = 0
    resolved = 0
    historical_powers, live_powers = [], []
    for config in sweep():
        load, cop = config["load"], config["cop"]
        assert load < 0
        assert cop > 0
        historical = load / cop  # Archived pre-r05 Eq. (14), zero auxiliaries.
        assert historical < 0
        power = signed_power(
            load, 32.0, 40.0, lambda te, plr, cop=cop: cop, 0.0
        )
        assert power >= 0
        assert abs(power + historical) < 1e-10
        historical_powers.append(float(historical))
        live_powers.append(float(power))
        negative += historical < 0
        resolved += power >= 0
    print(
        "historical_cooling_sign_count", int(negative), "of", SWEEP_SIZE,
        "historical_power_kw_range", [min(historical_powers), max(historical_powers)],
        "r05_resolved_count", int(resolved),
        "live_power_kw_range", [min(live_powers), max(live_powers)],
    )
    assert negative == SWEEP_SIZE
    assert resolved == SWEEP_SIZE


def test_finding_conductance_identifiability():
    """A2: 200/200 nonunique splits, acknowledged by declaration in r05.

    This is evidence for the declared interpretation limit, not a demand for
    a code change or for the live model to identify individual conductances.
    """
    equivalent = 0
    maximum_error = 0.0
    for config in sweep():
        p = config["parameters"]
        alternative = equivalent_conductances(p)
        assert alternative.h_ms != p.h_ms
        args = forcing()
        args.update(
            outdoor=args["outdoor"][:24],
            occupancy=args["occupancy"][:24],
            conditioned=args["conditioned"][:24],
        )
        nominal, changed = simulate(p, **args), simulate(alternative, **args)
        error = max(
            np.max(np.abs(nominal.energy - changed.energy)),
            np.max(np.abs(nominal.mass - changed.mass)),
        )
        maximum_error = max(maximum_error, float(error))
        equivalent += error < 1e-10
    print(
        "finding_conductance_equivalence_count",
        int(equivalent),
        "of",
        SWEEP_SIZE,
        "max_state_or_energy_error",
        maximum_error,
    )
    assert equivalent == SWEEP_SIZE
