"""Additive explanation of the assimilated forecast, Eq. (31) of proposal r18.

The assimilated forecast is the exact sum of four parts at every forecast hour: the calendar Psi_k, the direct weather
path a0 T_e,k, the thermal memory a1 m_k and the assimilated correction e_hat_k (the forecast minus its base). Each part
is a property of the fitted model, not a post-hoc attribution. Reported per group: the covariance share
cov(c_k, y_hat) / var(y_hat) of each part (the shares sum to one), its standard deviation on the test hours, its mean
absolute contribution, and the change of level each base part supplies between the training hours and the test hours,
beside the measured change.

Ported without numerical change from the development prototype (scripts/frf_v2.py: covariance_shares;
scripts/run_frf_v2.py: the explanation block of group_arms).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["31"],
    "invariants": ["parts_add_up_to_forecast", "covariance_shares_sum_to_one"],
}

import numpy as np

PARTS = ("calendar", "weather_direct", "thermal_memory", "assimilated_correction")
CORRECTION = "assimilated_correction"


def decompose(base_parts, forecast, targets):
    """{part: values at the target hours} whose sum is `forecast`; the correction is the forecast minus the base.

    `base_parts` holds the base's parts over every hour (pi5rc.assimilation.physics_bases), `forecast` and `targets`
    share the shape (origins, horizon). Raises when the parts do not add up to the forecast."""
    forecast = np.asarray(forecast, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if forecast.shape != targets.shape:
        raise ValueError("the forecast and its target hours must share one shape")
    pieces = {name: np.asarray(part, dtype=float)[targets] for name, part in base_parts.items()}
    base = sum(np.asarray(part, dtype=float) for part in base_parts.values())
    pieces[CORRECTION] = forecast - base[targets]
    if not np.allclose(sum(pieces.values()), forecast, equal_nan=True):
        raise ValueError("the explanation must add up to the forecast")
    return pieces


def covariance_shares(components):
    """cov(c_k, y_hat) / var(y_hat) for an additive forecast y_hat = sum_k c_k over the hours where every part is
    finite; the shares sum to one."""
    parts = {k: np.asarray(v, dtype=float).ravel() for k, v in components.items()}
    finite = np.all(np.isfinite(np.vstack(list(parts.values()))), axis=0)
    parts = {k: v[finite] for k, v in parts.items()}
    total = sum(parts.values())
    centred = total - total.mean()
    var = float(centred @ centred)
    return {k: float((v - v.mean()) @ centred / var) for k, v in parts.items()}


def summarize(base_parts, forecast, targets, y, fit_mask):
    """Per-part mean absolute contribution, test standard deviation and covariance share of one forecast, the level
    shift each base part supplies (mean at the target hours minus mean over the training hours) and the measured one."""
    pieces = decompose(base_parts, forecast, targets)
    y = np.asarray(y, dtype=float)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    base = sum(np.asarray(part, dtype=float) for part in base_parts.values())
    train_rows = fit_mask & np.isfinite(base)
    targets = np.asarray(targets, dtype=int)
    return {
        "mean_abs": {k: float(np.nanmean(np.abs(v))) for k, v in pieces.items()},
        "test_std": {k: float(np.nanstd(v)) for k, v in pieces.items()},
        "level_shift_vs_train": {k: float(np.mean(np.asarray(base_parts[k], dtype=float)[targets])
                                          - np.mean(np.asarray(base_parts[k], dtype=float)[train_rows]))
                                 for k in base_parts},
        "covariance_share": covariance_shares(pieces),
        "measured_level_shift_vs_train": float(np.nanmean(y[targets]) - np.nanmean(y[fit_mask])),
    }


__all__ = ["CORRECTION", "PARTS", "covariance_shares", "decompose", "summarize"]
