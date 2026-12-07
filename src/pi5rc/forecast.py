"""Group prediction and rolling-origin forecasts of the frozen physics (protocol v08).

The state at each origin is initialised by running the physics over the 168 preceding hours of the
context window with only the observed outdoor temperature and the occupancy indicator, from the
analytic steady state of the first context hour. No consumption enters the state (r15 A7).
Over the horizon the observed outdoor temperature is used, so a forecast is conditional on it; the
sensitivity variant holds the temperature of the origin hour constant over the horizon.
"""

from __future__ import annotations

__provenance__ = {
    "assumptions": ["A7"],
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Hourly discretization", "Physics-informed loss", "Declared assumptions"],
    "equations": ["4", "9", "14", "15", "16"],
    "invariants": ["state_from_exogenous_inputs", "origin_held_sensitivity", "forecast_matches_full_run"],
}

import numpy as np

from .cop import COP_0, electrical_power_constant
from .damping import dampings
from .emitter import affine_states
from .energy import hourly_energy
from .load_solve import conditioned_load
from .loss_physics import physics_residual
from .parameters import NAMES, Parameters
from .schedule import F_AIR, T_OCC, schedule_values
from .step import driving_terms

CONTEXT = 168
HORIZON = 24

_WIDE = {n: (0.0, 1e9) for n in NAMES}
_WIDE["c_m"] = (1e-9, 1e9)


def make_parameters(values, bounds=None):
    """Parameters from the seven values in NAMES order, with wide default bounds."""
    bounds = bounds or tuple(_WIDE[n] for n in NAMES)
    return Parameters(*[float(v) for v in values], bounds=tuple(bounds))


MODES = ("abs", "heating", "cooling")


def _clip_load(load, mode):
    """'abs' (default) leaves the load as it is (the power is then |load| / COP); 'heating' keeps only the
    nonnegative load (heat delivered), 'cooling' only the nonpositive one."""
    if mode == "abs":
        return load
    if mode == "heating":
        return np.maximum(load, 0.0)
    if mode == "cooling":
        return np.minimum(load, 0.0)
    raise ValueError(f"mode must be one of {MODES}")


def _setpoint_value(setpoint):
    """T_OCC when None; a scalar or a per-hour array otherwise."""
    if setpoint is None:
        return T_OCC
    value = np.asarray(setpoint, dtype=float)
    return float(value) if value.ndim == 0 else value


def group_model(theta, psi, outdoor, occupancy, *, cop0=COP_0, auxiliary=0.0, single_damping=False, mode="abs", setpoint=None):
    """The physical model of one group over an hourly window.

    `mode` is 'abs' (default: the load of either sign is billed as |load| / COP_0, as always), 'heating' (the load is
    clipped at zero from below) or 'cooling' (from above); `setpoint` is the conditioned setpoint, a scalar or a
    per-hour array (default T_OCC). With the defaults nothing changes.

    Returns a dict with the energy (kWh, Eq. 15), the load, the emitted mass-temperature state and the
    physical residual of Eq. (16) (zero outside the hours of the mode it is computed for).
    """
    p = make_parameters(theta)
    sp = _setpoint_value(setpoint)
    outdoor = np.asarray(outdoor, dtype=float)
    occupancy = np.asarray(occupancy)
    ga, gm, setpoint = schedule_values(occupancy, p.kappa, F_AIR, sp, sp)
    state = affine_states(psi, outdoor, occupancy)
    # An hour with o_k in (0, 1) (a shifted schedule edge) is conditioned for that fraction of the hour:
    # the conditioned load counts in proportion. For a binary o_k the fraction is 1 and nothing changes.
    fraction = np.minimum(np.asarray(occupancy, dtype=float), 1.0)
    load = np.where(
        occupancy.astype(bool),
        _clip_load(conditioned_load(p, outdoor, state[:-1], setpoint, ga) * fraction, mode),
        0.0,
    )
    energy = hourly_energy(electrical_power_constant(load, cop0, auxiliary), 1.0)
    kc, kf = dampings(p)
    if single_damping:
        kf = kc
    uc, uf = driving_terms(p, outdoor, setpoint, ga, gm)
    residual = np.zeros(outdoor.shape)
    for mode, k, u in ((True, kc, uc), (False, kf, uf)):
        mask = occupancy.astype(bool) == mode
        residual[mask] = physics_residual(state, k, u, 1.0, p.c_m)[mask]
    return {"energy": energy, "load": load, "state": state, "residual": residual}


def forecast_window(
    theta,
    psi,
    outdoor,
    occupancy,
    origin,
    *,
    horizon=HORIZON,
    context=CONTEXT,
    cop0=COP_0,
    auxiliary=0.0,
    origin_held=False,
    single_damping=False,
    mode="abs",
    setpoint=None,
):
    """Energy forecast over [origin, origin + horizon) from the context window before the origin.

    `origin` is the index of the first forecast hour. With origin_held the outdoor temperature of the
    origin hour is held constant over the horizon (sensitivity run); otherwise the observed series is used.
    """
    outdoor = np.asarray(outdoor, dtype=float)
    occupancy = np.asarray(occupancy)
    start, end = origin - context, origin + horizon
    if start < 0 or end > outdoor.size:
        raise ValueError("The origin needs a full context window before it and a full horizon after it")
    window_outdoor = outdoor[start:end].copy()
    if origin_held:
        window_outdoor[context:] = outdoor[origin]
    sp = _setpoint_value(setpoint)
    if not np.isscalar(sp):
        sp = np.asarray(sp)[start:end]
    result = group_model(
        theta,
        psi,
        window_outdoor,
        occupancy[start:end],
        cop0=cop0,
        auxiliary=auxiliary,
        single_damping=single_damping,
        mode=mode,
        setpoint=sp,
    )
    return result["energy"][context:]


def forecast_origins(theta, psi, outdoor, occupancy, origins, **kwargs):
    """Forecasts at each origin, an array of shape (number of origins, horizon)."""
    return np.array([forecast_window(theta, psi, outdoor, occupancy, o, **kwargs) for o in origins])
