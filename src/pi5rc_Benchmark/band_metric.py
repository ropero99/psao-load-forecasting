# Copied unchanged from exploration/toy-v2/band_metric.py (declared before any result of the exploration was read);
# protocol v09 E6 adopts it as its band metric and eta criterion. Do not edit the logic here.
"""Corrected band error and eta criterion (EXPLORATORY, odd/tasks/toy-v2-exploration.md, spec S6).

DECLARED BEFORE ANY RESULT OF TOY V2 WAS READ. Do not change after seeing results.

(a) Bands: periods 168, 24, 12 and 8 h, read from the approved Welch spectrum (`pi5rc.loss_spectral
    .welch_spectrum`: Hann window, mean removed per segment, 50 % overlap). Test block: the approved
    L = 672, hop 336 (bins 4, 28, 56, 84). The validation block (576 h) holds no 672 h segment, so for it
    the same functions run with L = 336, hop 168 (bins 2, 14, 28, 42; 336 is divisible by 168, 24, 12, 8).
    This is the only change of Welch settings.

(b) Error per band b: |log((B_hat_b + floor) / (B_meas_b + floor))|. `floor` is the noise floor of the
    MEASURED series: the mean of its spectrum over the bins with period <= 3 h (its white-noise plateau),
    one value per series. A band is "measurable" when B_meas_b > 3 * floor. The summary error is the mean
    over the measurable bands only; the module reports which ones. With no measurable band the summary is
    NaN (the series has nothing a spectral term could be judged on). Adding the floor to both sides means
    differences confined to power at or below the noise plateau cannot move the score.

(c) eta criterion over the grid {0.01, 0.1, 1.0}: keep the etas whose validation NRMSE exceeds that of
    eta = 0 by at most 2 pp (the v08 admissibility rule); among them choose the one with the LOWEST
    validation corrected band error (exact ties resolve to the largest eta, as in v08). If the best
    admissible band error does not beat that of eta = 0 by more than NOISE_MARGIN (0.05 log units, an
    a-priori choice: about 5 % of band power, below the sampling spread of a two-segment Welch estimate
    so it is a minimum, not a significance test), select eta = 0 and say so. No smaller-eta preference.
"""

from __future__ import annotations

import numpy as np

from pi5rc.loss_spectral import HOP, LENGTH, PERIODS_HOURS, welch_spectrum

FLOOR_MAX_PERIOD = 3.0  # hours: periods at or below this define the white-noise plateau
MEASURABLE_FACTOR = 3.0  # a band counts when its measured power exceeds 3 x floor
ETA_GRID = (0.01, 0.1, 1.0)
ADMISSIBLE_PP = 2.0  # same validation NRMSE tolerance as experiment_e6
NOISE_MARGIN = 0.05  # minimum validation band-error improvement over eta = 0, log units


def welch_white_level(sd):
    """Expected `welch_spectrum` bin power of white noise of sd `sd` (Hann, per-segment mean removed): sd^2."""
    return sd**2


def _floor(spec, length):
    bins = np.arange(length // 2 + 1)
    plateau = bins >= length / FLOOR_MAX_PERIOD
    return float(np.mean(spec[plateau]))


def band_error(pred, meas, *, length=LENGTH, hop=HOP):
    """Corrected band error of `pred` against `meas` (hourly series of one contiguous block)."""
    sp, sm = welch_spectrum(pred, length, hop), welch_spectrum(meas, length, hop)
    floor = _floor(sm, length)
    bands = {}
    for period in PERIODS_HOURS:
        j = length // period
        b_hat, b_meas = float(sp[j]), float(sm[j])
        bands[period] = {
            "pred_power": b_hat, "meas_power": b_meas,
            "error": float(abs(np.log((b_hat + floor) / (b_meas + floor)))),
            "measurable": bool(b_meas > MEASURABLE_FACTOR * floor),
        }
    used = [p for p in PERIODS_HOURS if bands[p]["measurable"]]
    summary = float(np.mean([bands[p]["error"] for p in used])) if used else float("nan")
    return {"floor": floor, "bands": bands, "used_periods": used, "summary": summary}


def select_eta(validation_nrmse, validation_band):
    """Return (eta, reason). Both arguments map eta (0.0 and the grid) to the validation value; band errors
    may be NaN (no measurable band), which counts as no information."""
    base = validation_nrmse[0.0]
    ok = [e for e in ETA_GRID if validation_nrmse[e] - base <= ADMISSIBLE_PP and np.isfinite(validation_band[e])]
    if not ok or not np.isfinite(validation_band[0.0]):
        return 0.0, "eta = 0: no admissible eta with a measurable band error (or eta = 0 unscored)"
    best = min(validation_band[e] for e in ok)
    gain = validation_band[0.0] - best
    if gain <= NOISE_MARGIN:
        return 0.0, f"eta = 0: best admissible validation band error improves by {gain:.3f} <= noise margin {NOISE_MARGIN}"
    eta = max(e for e in ok if validation_band[e] == best)
    return eta, f"eta = {eta}: validation band error {best:.3f} vs {validation_band[0.0]:.3f} at eta = 0"
