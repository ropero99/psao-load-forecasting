"""Toy worlds T0a and T0b, the T1 negative controls and T2 (moderate) and T2_strong of protocol v11 (toy gate, S10 and S11).

`make_toy_campaign(..., variant=...)` delegates here, except "T0_base" and its alias "T0a" (the clean world: exact
5R1C plus noise, bit identical to the former clean T0, built in `toy_world`). "T0b" is T0a plus two planted
mechanisms declared in `toy_world`: (a) an hour-of-day residual the bounded corrector can learn (H5) and (b)
narrow-band energy at the weekly, daily and semi-daily cycles that the physics reproduces only partly (H4a).
`variant=None` and "T0" stay the planted world (= T0b: its bytes are those the default built since the planting).
Every variant reuses the true parameters (tau 5/6/4/7 h), the real hourly axis, outdoor temperature, blocks and
nominal o_k, the same noise stream (seed + 1, same call order) and the same planted draws (seed + 3). The truth
dict keeps the T0a keys and adds `variant`, `switched_off`, `clean_energy` (the noise-free energy that generated
each group, = physics_energy + planted_residual + planted_spectral), `physics_energy`, `planted_residual`,
`planted_spectral` and, for T2, `mismatch` and `actual_occupancy`.

Each control starts from the world it controls and differs from it by its one mechanism:
- T1_no_temperature (base T0a): the energy is generated at a constant outdoor temperature (the mean), so the
  temperature the campaign reports carries no information about the consumption (a permuted series would keep
  the diurnal cycle and its correlation). Nothing is planted; the noise form and stream are T0a's.
- T1_no_spectral (base T0b): T0b minus ONLY the planted spectral component (b), subtracted directly (a low-pass
  would also remove the 24 and 12 h harmonics of the planted residual (a), which this control keeps). The noise
  realisation is T0b's own, so base minus control equals (b) exactly (away from the clip at zero).
- T1_no_residual (base T0b): T0b minus ONLY the planted residual (a), same exactness and the same noise form,
  stream and spectral content; the control therefore differs from T0b by nothing else.
- T2 (base T0a, the MODERATE mismatch the gate reads, S15): a two-thermal-mass simulator (the fitted 5R1C has one),
  per-hour occupancy noise on the gains and a schedule shifted by SHIFT_MINUTES, with NO planted parts, so the gap to
  the matched T0a is the mismatch only. The fitted model sees the nominal occupancy (`truth["occupancy"]`).
  Its intensities are HALF of the former ones: FAST_CAPACITY_SHARE 0.15, OCCUPANCY_NOISE 0.125, SHIFT_MINUTES 15.
- T2_strong (base T0a): the same simulator at the former constants (the `*_STRONG` ones: 0.3, 0.25, 30 minutes), whose
  bytes are those T2 built before it was split in two intensities. Reported by the gate as a diagnostic only
  (no verdict, no effect on the gate rule).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pi5rc.cop import COP_0, electrical_power_constant
from pi5rc.energy import hourly_energy
from pi5rc.forecast import group_model, make_parameters
from pi5rc.load_solve import solve
from pi5rc.occupancy import build_occupancy, load_calendar
from pi5rc.schedule import F_AIR, T_OCC, schedule_values
from pi5rc.schedule_perturbation import shift_schedule
from pi5rc.simulate import simulate
from pi5rc.step import mass_step

from .data_loader import load_campaign
from .toy_world import (
    AUXILIARY,
    NOISE_ADDITIVE,
    NOISE_RELATIVE,
    make_toy_campaign,
    planted_residual,
    planted_spectral,
    true_parameters,
)

NEGATIVE_CONTROLS = ("T1_no_temperature", "T1_no_spectral", "T1_no_residual")
VARIANTS = ("T0", "T0a", "T0b", "T0_base") + NEGATIVE_CONTROLS + ("T2", "T2_strong")
T2_VARIANTS = ("T2", "T2_strong")
GROUPS = ("S", "A", "C", "L")

# Intensities of the T2 mismatch (declared before any declared-scale result, toy gate S15). The moderate ones are T2's
# (half of the strong ones); the strong ones are the former T2's and build T2_strong.
SHIFT_MINUTES = 15  # moderate: minutes the nominal schedule is shifted in the generator
OCCUPANCY_NOISE = 0.125  # moderate: sd of the multiplicative per-hour occupancy noise
FAST_CAPACITY_SHARE = 0.15  # moderate: share of the fitted c_m in the fast mass; the slow mass holds the rest
SHIFT_MINUTES_STRONG = 30
OCCUPANCY_NOISE_STRONG = 0.25
FAST_CAPACITY_SHARE_STRONG = 0.3
MISMATCH_INTENSITY = {
    "T2": {"shift": SHIFT_MINUTES, "noise": OCCUPANCY_NOISE, "share": FAST_CAPACITY_SHARE},
    "T2_strong": {"shift": SHIFT_MINUTES_STRONG, "noise": OCCUPANCY_NOISE_STRONG, "share": FAST_CAPACITY_SHARE_STRONG},
}


def _two_mass_energy(theta, outdoor, actual_occ, conditioned, fraction, auxiliary, share=FAST_CAPACITY_SHARE):
    """Energy of a two-thermal-mass building: the fast and slow masses share the fitted conductances and
    the capacity is split between them; the load sees their capacity-weighted mean temperature."""
    p = make_parameters(theta)
    w = share
    p_fast = replace(p, c_m=p.c_m * w)
    p_slow = replace(p, c_m=p.c_m * (1 - w))
    ga, gm, setpoints = schedule_values(actual_occ, p.kappa, F_AIR, T_OCC, T_OCC)
    n = len(outdoor)
    m_fast = m_slow = float(outdoor[0])
    load = np.zeros(n)
    for i in range(n):
        mean_mass = w * m_fast + (1 - w) * m_slow
        _, load[i] = solve(p, outdoor[i], mean_mass, ga[i], conditioned=bool(conditioned[i]), setpoint=setpoints[i])
        m_fast = mass_step(p_fast, m_fast, outdoor[i], setpoints[i], ga[i], gm[i], conditioned=bool(conditioned[i]), dt=1.0)
        m_slow = mass_step(p_slow, m_slow, outdoor[i], setpoints[i], ga[i], gm[i], conditioned=bool(conditioned[i]), dt=1.0)
    load = load * fraction
    return hourly_energy(electrical_power_constant(load, COP_0, auxiliary), 1.0)


def _simulated_energy(theta, outdoor, occ, aux, seed):
    sim = simulate(
        make_parameters(theta), outdoor, occ.astype(float), occ.astype(bool),
        initial_mass=float(outdoor[0]), air_fraction=F_AIR, occupied=T_OCC, setback=T_OCC,
        capacity=1e9, cop_map=lambda te, plr: COP_0, auxiliary=aux, dt=1.0, seed=seed, noise_std=0.0,
    )
    return hourly_energy(electrical_power_constant(sim.load, COP_0, aux), 1.0)


T2_SWITCHES = ["fitted structure: two thermal masses", "exact occupancy: occupancy noise", "nominal schedule: shifted schedule"]
PLANTED_WORLDS = ("T0", "T0b", "T1_no_spectral", "T1_no_residual")  # built on T0b


def make_variant_campaign(root, calendar_path, seed, variant):
    """Return (campaign, truth) of a toy variant; see the module docstring."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if variant in ("T0_base", "T0a"):
        return make_toy_campaign(root, calendar_path, seed=seed, variant="T0_base")
    real = load_campaign(root)
    calendar = load_calendar(calendar_path)
    truth = true_parameters(seed)
    rng = np.random.default_rng(seed + 1)
    occ_rng = np.random.default_rng(seed + 2)
    planted_rng = np.random.default_rng(seed + 3)
    n = len(real.outdoor)
    sim_outdoor = real.outdoor
    if variant == "T1_no_temperature":
        sim_outdoor = np.full(n, float(real.outdoor.mean()))
    planted = variant in PLANTED_WORLDS
    intensity = MISMATCH_INTENSITY.get(variant)
    groups, occupancy, clean_energy, actual_occupancy = {}, {}, {}, {}
    physics_energy, residual_energy, spectral_energy = {}, {}, {}
    for group, theta in truth.items():
        occ = build_occupancy(real.timestamps, group, calendar)
        occupancy[group] = occ
        aux = AUXILIARY[group]
        sim_seed = int(rng.integers(1 << 31))
        if variant in T2_VARIANTS:
            shifted = shift_schedule(occ, intensity["shift"])
            noisy_occ = np.clip(shifted * (1 + intensity["noise"] * occ_rng.normal(size=n)), 0.0, 1.0)
            actual_occupancy[group] = noisy_occ
            physics = _two_mass_energy(theta, real.outdoor, noisy_occ, shifted > 0, np.minimum(shifted, 1.0), aux, intensity["share"])
        else:
            physics = _simulated_energy(theta, sim_outdoor, occ, aux, sim_seed)
        residual, spectral = np.zeros(n), np.zeros(n)
        if planted:  # the planted parts of T0b, scaled by the mean of its physics (real temperature, exact 5R1C)
            conditioned = occ > 0
            residual = planted_residual(real.timestamps, group, float(physics.mean()), conditioned, real.outdoor)
            spectral = planted_spectral(planted_rng, n, float(physics.mean()), conditioned)
        full = physics + residual + spectral  # the clean signal of the base world (T0b, or T0a-like when nothing is planted)
        n1, n2 = rng.normal(size=full.shape), rng.normal(size=full.shape)
        noisy = full * (1 + NOISE_RELATIVE * n1) + NOISE_ADDITIVE * n2
        if variant == "T1_no_residual":  # the base noise realisation is kept, only (a) leaves
            noisy, full, residual = noisy - residual, full - residual, np.zeros(n)
        elif variant == "T1_no_spectral":
            noisy, full, spectral = noisy - spectral, full - spectral, np.zeros(n)
        clean_energy[group] = full
        physics_energy[group], residual_energy[group], spectral_energy[group] = physics, residual, spectral
        groups[group] = np.maximum(noisy, 0.0)
    switched = {
        "T0": [],
        "T0b": [],
        "T1_no_temperature": ["useful outdoor temperature (generated at a constant outdoor temperature)"],
        "T1_no_spectral": ["spectral term (the planted band energy (b) is removed; the planted residual stays)"],
        "T1_no_residual": ["learnable residual (the planted hour-of-day residual (a) is removed; the planted band energy stays)"],
        "T2": T2_SWITCHES,
        "T2_strong": T2_SWITCHES,
    }[variant]
    out = {"parameters": truth, "occupancy": occupancy, "auxiliary": dict(AUXILIARY),
           "variant": variant, "switched_off": switched, "clean_energy": clean_energy,
           "physics_energy": physics_energy, "planted_residual": residual_energy, "planted_spectral": spectral_energy}
    if variant in T2_VARIANTS:
        out["actual_occupancy"] = actual_occupancy
        out["mismatch"] = {
            "schedule_shift_minutes": intensity["shift"],
            "occupancy_noise_sd": intensity["noise"],
            "thermal_masses": 2,
            "fast_capacity_share": intensity["share"],
        }
    return replace(real, groups=groups), out


def frozen_physics_nrmse(campaign, truth, group, seed, *, max_nfev=150, mu_grid=(1e-3,)):
    """Validation NRMSE (per cent of the mean) of the fitted, frozen 5R1C physics on one group. Runs a fit:
    heavy for the full campaign, so the gate runner calls it, never the unit tests."""
    from pi5rc.fit_real import fit_group

    occ = truth["occupancy"][group]
    result = fit_group(
        campaign.groups[group], campaign.outdoor, occ, campaign.blocks, auxiliary=AUXILIARY[group],
        seed=seed, mu_grid=mu_grid, max_nfev=max_nfev,
    )
    v = campaign.blocks["validation"]
    pred = group_model(result["theta"], result["psi"], campaign.outdoor[: v.stop], occ[: v.stop],
                       auxiliary=AUXILIARY[group])["energy"]
    return 100 * float(np.sqrt(np.mean((pred[v] - campaign.groups[group][v]) ** 2)) / campaign.groups[group][v].mean())


def matched_pair(root, calendar_path, seed, variant="T2"):
    """The matched T0a world and the T2 (or T2_strong) world built on it, same seed: ((campaign, truth), (campaign, truth))."""
    if variant not in T2_VARIANTS:
        raise ValueError(f"matched_pair needs one of {T2_VARIANTS}, not {variant!r}")
    return make_toy_campaign(root, calendar_path, seed=seed, variant="T0a"), make_toy_campaign(root, calendar_path, seed=seed, variant=variant)


def mismatch_gap(root, calendar_path, groups=GROUPS, seeds=(20261001,), nrmse_fn=None, variant="T2"):
    """Gap of the protocol v11 T2 definition: NRMSE of the frozen physics under mismatch minus NRMSE on the
    matched T0a world, same groups and same seeds (the seed builds both worlds and seeds the fit). `variant` is "T2"
    (moderate, the gate's) or "T2_strong".

    `nrmse_fn(campaign, truth, group, seed)` defaults to `frozen_physics_nrmse` (fits; heavy). Returns the
    gap per (group, seed), per group (mean over seeds) and overall, in percentage points of NRMSE.
    """
    nrmse_fn = nrmse_fn or frozen_physics_nrmse
    per_group_seed = {}
    for seed in seeds:
        (c0, t0), (c2, t2) = matched_pair(root, calendar_path, seed, variant)
        for group in groups:
            per_group_seed[(group, seed)] = nrmse_fn(c2, t2, group, seed) - nrmse_fn(c0, t0, group, seed)
    per_group = {g: float(np.mean([per_group_seed[(g, s)] for s in seeds])) for g in groups}
    return {"per_group_seed": per_group_seed, "per_group": per_group,
            "mean": float(np.mean(list(per_group.values())))}
