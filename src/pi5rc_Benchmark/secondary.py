"""Secondary measures declared by protocol v09 for E1, E2 and E7: MAE and RMSE in kWh, the MAE at each of the
24 steps of the window, the growth of that error with the step (slope, kWh per step) and the NRMSE by hour of
day. Computed before the draw arrays are dropped from the record. `draws_by_arm[arm][group]` has shape
(draws, origins, 24); every figure is the mean over the draws of the per-draw value."""

from __future__ import annotations

import numpy as np

from .experiments import measured_windows


def secondary_measures(draws_by_arm, campaign, origins):
    stamps = np.asarray(campaign.timestamps).astype("datetime64[h]")
    out = {}
    for arm, per_group in draws_by_arm.items():
        out[arm] = {}
        for group, draws in per_group.items():
            meas = measured_windows(campaign.groups[group], origins)
            err = np.asarray(draws, float) - meas[None]
            hours = np.stack([(stamps[o : o + 24] - stamps[o : o + 24].astype("datetime64[D]").astype("datetime64[h]")).astype(int) for o in origins])
            by_hour = []
            for h in range(24):
                mask = hours == h
                if not mask.any():
                    by_hour.append(float("nan"))
                    continue
                mean = meas[mask].mean()
                if not mean > 0:  # a group that never draws power at this hour has no scale to normalise by
                    by_hour.append(float("nan"))
                    continue
                rmse = np.mean([np.sqrt(np.mean(e[mask] ** 2)) for e in err])
                by_hour.append(float(100 * rmse / mean))
            per_step = np.mean(np.abs(err), axis=(0, 1))
            out[arm][group] = {
                "mae_kwh": float(np.mean(np.abs(err))),
                "rmse_kwh": float(np.mean([np.sqrt(np.mean(e**2)) for e in err])),
                "per_step_mae": [float(x) for x in per_step],
                "error_growth_per_step": float(np.polyfit(np.arange(24), per_step, 1)[0]),
                "nrmse_by_hour": by_hour,
            }
    return out
