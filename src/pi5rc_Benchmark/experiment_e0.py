"""E0 of protocol v09: gate G0, the outdoor temperature beyond the hour-of-day profile.

Two regressions per group are fitted on the training block only: the hour-of-day by weekday/weekend
profile, and the same profile plus a cubic polynomial of the outdoor temperature. Both are read on the
validation block, one step ahead. The gate is the NRMSE of the profile minus that of the profile plus
temperature, at least THRESHOLD_PP percentage points, in each of the groups S and L. Groups A and C are
reported descriptively and carry no gate. No significance test is run and no Holm family is formed.
"""

from __future__ import annotations

import numpy as np

from .experiments import measured_windows
from .reference_arms import fit_profile, profile_predictions
from .splits import origin_indices
from .stats import nrmse

THRESHOLD_PP = 1.0
GATE_GROUPS = ("S", "L")
GROUPS = ("S", "A", "C", "L")
MIN_VALID_HOURS = 24
VERDICTS = ("gate passed", "gate failed", "inconclusive", "descriptive")


def _group(campaign, group, origins):
    series = np.asarray(campaign.groups[group], float)
    try:
        measured = measured_windows(series, origins)
        if measured.size < MIN_VALID_HOURS or not np.all(np.isfinite(measured)) or measured.mean() <= 0:
            return {"verdict": "inconclusive", "reason": "validation block holds too few valid hours"}
        train = campaign.blocks["train"]
        if not np.all(np.isfinite(series[train])):
            return {"verdict": "inconclusive", "reason": "the training block holds invalid hours"}
        row = {}
        for tag, cubic in (("profile", False), ("temperature", True)):
            model = fit_profile(series, campaign.outdoor, campaign.timestamps, train, cubic=cubic)
            pred = profile_predictions(model, campaign.outdoor, campaign.timestamps, origins)
            err = pred - measured
            row[f"nrmse_{tag}"] = nrmse(pred, measured)
            row[f"mae_{tag}"] = float(np.mean(np.abs(err)))
            row[f"rmse_{tag}"] = float(np.sqrt(np.mean(err**2)))
    except ValueError as exc:
        return {"verdict": "inconclusive", "reason": str(exc)}
    row["difference_pp"] = row["nrmse_profile"] - row["nrmse_temperature"]
    if group in GATE_GROUPS:
        row["verdict"] = "gate passed" if row["difference_pp"] >= THRESHOLD_PP else "gate failed"
    else:
        row["verdict"] = "descriptive"
    return row


def run_e0(campaign):
    """Per-group record: both NRMSEs, MAE and RMSE of both regressions, the difference and the verdict."""
    origins = origin_indices(campaign.splits, campaign.timestamps, "validation")
    return {g: _group(campaign, g, origins) for g in GROUPS}


def gate_passed(result, group):
    """True or False for a gate group once decided; None for A and C and for an inconclusive gate."""
    verdict = result[group]["verdict"]
    if group not in GATE_GROUPS or verdict == "inconclusive":
        return None
    return verdict == "gate passed"
