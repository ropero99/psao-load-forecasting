"""Four-group toy campaign with known parameters, for the proof of concept (protocol v08).

The measured campaign is not touched. The toy keeps the real hourly axis, the real outdoor temperature,
the block sizes and the o_k of each group, and replaces the energy of the four groups by the energy of
the 5R1C model with known parameters (constant COP, constant auxiliary) plus multiplicative and additive
noise. The true parameters are returned beside it so a fit can be compared with the truth.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pi5rc.cop import COP_0, electrical_power_constant
from pi5rc.energy import hourly_energy
from pi5rc.forecast import make_parameters
from pi5rc.loss_prior import PRIOR_V08, SHARE_NAMES
from pi5rc.occupancy import build_occupancy, load_calendar
from pi5rc.schedule import F_AIR, T_OCC
from pi5rc.simulate import simulate

from .data_loader import load_campaign

# Target mean hourly energy (kWh) of each group over its CONDITIONED hours, of the order of the measured
# weekday class-hour levels (A and C are scheduled; S and L are always conditioned).
MEAN_ENERGY = {"S": 6.0, "A": 7.1, "C": 26.0, "L": 75.0}
AUXILIARY = {"S": 0.0, "A": 0.04, "C": 0.30, "L": 0.0}
TRUE_TAU_HOURS = {"S": 5.0, "A": 6.0, "C": 4.0, "L": 7.0}
SHARE_SPREAD = 0.3
NOISE_RELATIVE = 0.03
NOISE_ADDITIVE = 0.01

# Planted mechanisms of the T0b world (protocol v11, toy gate S10, S11). T0a (= T0_base) is the world without them.
# Both are measured against REFERENCE_MEAN, the mean of the noise-free 5R1C energy of the group over the whole
# series (the quantity the corrector bound s = beta x mean training energy is built from), and act only on
# the conditioned hours (o_k > 0), so no planted part appears while a scheduled group is off.
#
# (a) PLANTED RESIDUAL for H5: a periodic component tied to the hour of the day that the 5R1C does not
#     explain: RESIDUAL_AMPLITUDE x reference mean x a 24 h shape with two harmonics (24 and 12 h,
#     relative weights RESIDUAL_HARMONICS, a phase per group) scaled to a peak of one. Peak = 0.15 of the
#     reference mean = 0.6 of the corrector bound s = 0.25 x mean training energy. It depends on no temperature, no weekday and no
#     lagged consumption, so the exogenous inputs of the corrector (hour sin/cos, o_k) determine it.
# (b) PLANTED SPECTRAL CONTENT for H4a: narrow-band noise around the weekly (168 h), daily (24 h) and
#     semi-daily (12 h) cycles, SPECTRAL_SD x reference mean of standard deviation per band, half-width
#     SPECTRAL_HALF_WIDTH cycles per hour (1.5 bins of the 672 h Welch grid). Its phase wanders, so it
#     is not a function of the hour of the day, the weekday or the temperature: a corrector cannot learn it
#     (T1_no_residual keeps it and stays unlearnable), while its Welch band power, which ignores phase, is what a
#     spectral term can match. The fitted physics reproduces only the part its schedule and temperature
#     drive. The 8 h band (bin 84) is left out: nothing is planted there and it stays below the 3 x noise-floor
#     rule of the band metric in groups S and L.
# Declared values, tuned on small runs (1 seed, E7 and E6 on groups S and L, 2026-11-19): amplitude 0.10 left the
# bounded corrector with no gain (the exact-physics gain was 0.1 pp), 0.125 kept it in S and L only
# marginally (L was discarded for some spectral amplitudes), 0.15 keeps it in S and L for every spectral
# amplitude tried up to 0.03. The spectral amplitude is the largest that keeps the corrector alive: at
# 0.05 and above the unlearnable band noise wipes the corrector gain out in L, below 0.02 the spectral term
# selects no eta. A third (8 h) harmonic of (a) was dropped because it made the 8 h band measurable.
# Known limit: in A and C the bound s (a quarter of a mean that is dominated by off hours) is
# smaller than the multiplicative noise, so the planted residual is inside the bound but its gain stays
# below 1 pp and the gate discards the corrector there; the planted spectral part is below the schedule's own
# band power in A and C, where the exact physics already reproduces the bands.
RESIDUAL_AMPLITUDE = 0.15
RESIDUAL_HARMONICS = (1.0, 0.6)
RESIDUAL_PHASES = {"S": (0.4, 1.3), "A": (1.9, 0.2), "C": (3.0, 2.4), "L": (5.0, 3.3)}
SPECTRAL_PERIODS = (168.0, 24.0, 12.0)
SPECTRAL_SD = (0.025, 0.025, 0.02)
SPECTRAL_HALF_WIDTH = 1.5 / 672


def true_parameters(seed):
    """Per group: seven true physical parameters whose shares are log-normal perturbations of the prior
    centres and whose time constant is TRUE_TAU_HOURS; the scale follows the target mean load."""
    rng = np.random.default_rng(seed)
    out = {}
    for group, mean_energy in MEAN_ENERGY.items():
        load = max(mean_energy - AUXILIARY[group], 1e-3) * COP_0
        h_sum = load / 4.0
        centres = np.array([PRIOR_V08["shares"][n][0] for n in SHARE_NAMES])
        shares = centres * np.exp(SHARE_SPREAD * rng.normal(size=5))
        shares /= shares.sum()
        h = h_sum * shares
        probe = make_parameters([*h, 1.0, 0.0])
        from pi5rc.damping import dampings

        kc, _ = dampings(probe)
        out[group] = np.array([*h, TRUE_TAU_HOURS[group] * kc, 0.25 * load])
    return out


def planted_residual(timestamps, group, reference_mean, conditioned, outdoor):
    """(a) The hour-of-day residual in kWh: zero outside the conditioned hours, otherwise the group's 24 h
    shape (peak one) times RESIDUAL_AMPLITUDE x `reference_mean`. The shape is made orthogonal to the mean
    diurnal profile of `outdoor`, so the planted part carries no correlation with the temperature."""
    hours = np.arange(24)
    shape = sum(a * np.sin(2 * np.pi * (k + 1) * hours / 24 + ph)
                for k, (a, ph) in enumerate(zip(RESIDUAL_HARMONICS, RESIDUAL_PHASES[group])))
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    hour = (stamps - stamps.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    profile = np.array([np.mean(np.asarray(outdoor)[hour == h]) for h in hours])
    profile = profile - profile.mean()
    shape = shape - shape.mean()
    shape = shape - (shape @ profile) / (profile @ profile) * profile
    shape = shape / np.abs(shape).max()
    return RESIDUAL_AMPLITUDE * reference_mean * shape[hour] * np.asarray(conditioned, dtype=bool)


def planted_spectral(rng, n, reference_mean, conditioned):
    """(b) The narrow-band noise around the weekly, daily and semi-daily cycles in kWh, zero outside the
    conditioned hours. Draws from `rng` one normal series of length n per band, in a fixed order."""
    freqs = np.fft.rfftfreq(n, d=1.0)
    total = np.zeros(n)
    for period, sd in zip(SPECTRAL_PERIODS, SPECTRAL_SD):
        spec = np.fft.rfft(rng.normal(size=n))
        spec[np.abs(freqs - 1.0 / period) > SPECTRAL_HALF_WIDTH] = 0.0
        band = np.fft.irfft(spec, n=n)
        total += sd * reference_mean * band / band.std()
    return total * np.asarray(conditioned, dtype=bool)


def make_toy_campaign(root, calendar_path, seed=20261001, variant=None):
    """Return (campaign, truth): the real axis and outdoor temperature with simulated four-group energy.

    T0 is split in two named confirmation worlds (toy gate S11). "T0a" (alias "T0_base", same bytes) is the clean
    world: the exact 5R1C plus noise, bit identical to the former clean T0; it serves H1, H2a and H3a. "T0b" is
    T0a plus the planted residual and spectral content (module constants) and serves H4a and H5. `variant` None
    or "T0" stays the planted world (= T0b), so the callers that never named a world keep what they built since
    the planting; name T0a or T0b to be explicit. The T1 negative controls and T2 (model mismatch) are built by
    `toy_variants.make_variant_campaign`.
    """
    if variant not in ("T0_base", "T0a"):
        from .toy_variants import make_variant_campaign

        return make_variant_campaign(root, calendar_path, seed, variant or "T0")
    real = load_campaign(root)
    calendar = load_calendar(calendar_path)
    truth = true_parameters(seed)
    rng = np.random.default_rng(seed + 1)
    groups, occupancy = {}, {}
    for group, theta in truth.items():
        occ = build_occupancy(real.timestamps, group, calendar)
        occupancy[group] = occ
        p = make_parameters(theta)
        sim = simulate(
            p,
            real.outdoor,
            occ.astype(float),
            occ.astype(bool),
            initial_mass=float(real.outdoor[0]),
            air_fraction=F_AIR,
            occupied=T_OCC,
            setback=T_OCC,
            capacity=1e9,
            cop_map=lambda te, plr: COP_0,
            auxiliary=AUXILIARY[group],
            dt=1.0,
            seed=int(rng.integers(1 << 31)),
            noise_std=0.0,
        )
        energy = hourly_energy(electrical_power_constant(sim.load, COP_0, AUXILIARY[group]), 1.0)
        noisy = energy * (1 + NOISE_RELATIVE * rng.normal(size=energy.shape)) + NOISE_ADDITIVE * rng.normal(size=energy.shape)
        groups[group] = np.maximum(noisy, 0.0)
    campaign = replace(real, groups=groups)
    return campaign, {"parameters": truth, "occupancy": occupancy, "auxiliary": dict(AUXILIARY)}
