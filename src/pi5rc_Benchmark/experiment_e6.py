"""Experiment E6 of protocol v09: ablation of the spectral term (the proposal's H4a).

Arm one is the solved load identified with the spectral term at the weight eta chosen on the validation
block from {0.01, 0.1, 1} by the corrected band metric of `band_metric` (Welch segments of 336 h with hop
168 h on the validation block, 672 h with hop 336 h on the test block): the lowest validation band error
among the etas whose validation NRMSE exceeds that of eta = 0 by at most two percentage points, ties to
the largest eta, and eta = 0 when none improves it by more than 0.05 log units. Arm two is the same model
with eta = 0. H6a: the band error of (Ec. 22) on the test
block is lower with eta > 0, judged by a paired block bootstrap over blocks of 168 hours. H6b: the hourly
NRMSE does not grow by more than two percentage points. The two contrasts are Holm-corrected together and
the verdict of H6a cannot exceed partially supported, by design.
"""

from __future__ import annotations

import numpy as np

from pi5rc.forecast import forecast_origins
from pi5rc.groups import FOUR_GROUPS

from . import band_metric
from .draws_exec import map_draws
from .experiments import declared_inputs, draw_seeds, fit_group, measured_windows, test_origins, REPETITIONS, SEEDS
from .splits import origin_indices
from .stats import dm_hln, holm, nrmse, pooled_nrmse

ETA_GRID = band_metric.ETA_GRID
VALIDATION_WELCH = {"length": 336, "hop": 168}
ADMISSIBLE_PP = 2.0  # validation NRMSE tolerance for selecting eta, and the non-inferiority margin of H6b
BLOCK = 168
ALPHA = 0.05


def band_error(pred_series, meas_series, **welch):
    """Corrected band error summary (mean over the measured bands); NaN when no band is measured."""
    return band_metric.band_error(pred_series, meas_series, **welch)["summary"]


def select_eta(validation_nrmse, validation_band):
    """(eta, reason) by the corrected criterion of `band_metric`; eta = 0.0 means the term is not kept."""
    return band_metric.select_eta(validation_nrmse, validation_band)


def block_resample(n, rng, block=BLOCK):
    starts = rng.integers(0, n - block + 1, size=(n + block - 1) // block)
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def verdict(a_interval, h6b_holds, any_admissible, fall_ok=True):
    """H6a can be at most partially supported: when the band-error difference interval lies entirely below
    zero and H6b holds; not supported when it contains zero or lies above; inconclusive when no eta of the
    grid was admissible in any group. `fall_ok` is the toy gate's extra condition (the relative band-error fall
    reaches `min_band_fall`); True, the default, leaves the rule as it was."""
    if not any_admissible:
        return "inconclusive"
    return "partially supported" if a_interval[1] < 0 and h6b_holds and fall_ok else "not supported"


def noninferiority_dm(arm_eta, arm_zero, meas, *, margin_pp=ADMISSIBLE_PP):
    """E6.b (v09): Diebold-Mariano with the Harvey-Leybourne-Newbold correction on the daily origins of E3,
    read against the tolerance. The NRMSE of eta may exceed that of eta = 0 by `margin_pp` points iff
    SSE_eta <= c SSE_0 with c = ((rmse_0 + margin x mean) / rmse_0)^2, pooled over the four groups; the
    per-origin differential d = SSE_eta - c SSE_0, draws averaged within each origin, is tested one-sided
    (a negative mean means non-inferior). Returns the statistic, the one-sided p-value and the margin factor."""
    groups = list(meas)
    a = sum(np.mean(np.sum((np.asarray(arm_eta[g], float) - meas[g]) ** 2, axis=2), axis=0) for g in groups)
    b = sum(np.mean(np.sum((np.asarray(arm_zero[g], float) - meas[g]) ** 2, axis=2), axis=0) for g in groups)
    count = sum(meas[g].size for g in groups)
    mean = sum(float(meas[g].sum()) for g in groups) / count
    rmse0 = float(np.sqrt(b.sum() / count))
    c = ((rmse0 + margin_pp / 100.0 * mean) / rmse0) ** 2
    d = a - c * b
    statistic, p_two = dm_hln(d, 1)
    if statistic is None:
        return {"statistic": None, "p_value": None, "margin_factor": float(c), "origins": len(d)}
    p = p_two / 2 if statistic < 0 else 1 - p_two / 2
    return {"statistic": statistic, "p_value": float(p), "margin_factor": float(c), "origins": len(d)}


def _contiguous(origins, block):
    expected = block.start + 24 * np.arange(len(origins))
    if not np.array_equal(np.asarray(origins), expected):
        raise ValueError("The test origins must be contiguous daily windows covering the test block")


def _e6_draw(ctx, draw):
    """One draw of E6 for the four groups: the fits at eta = 0 and the grid, the selection on the validation
    block, and the test forecasts of both arms. Module level so a spawned worker can run it."""
    campaign, inputs, val_idx, test_idx = ctx["campaign"], ctx["inputs"], ctx["val_idx"], ctx["test_idx"]
    seed, out = draw["effective_seed"], {}
    for g in FOUR_GROUPS:
        def predict(fit, origins, g=g):
            return forecast_origins(fit["theta"], fit["psi"], campaign.outdoor, inputs["occupancy"][g], origins, auxiliary=inputs["auxiliary"][g])

        fits = {eta: fit_group(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], campaign.blocks,
                               auxiliary=inputs["auxiliary"][g], seed=seed, eta=eta, **ctx["fit_kwargs"])
                for eta in (0.0, *ETA_GRID)}
        val = {eta: nrmse(predict(f, val_idx), ctx["val_win"][g]) for eta, f in fits.items()}
        val_band = {e: band_metric.band_error(predict(f, val_idx).reshape(-1), ctx["val_series"][g], **VALIDATION_WELCH)["summary"]
                    for e, f in fits.items()}
        eta, reason = select_eta(val, val_band)
        zero_pred = predict(fits[0.0], test_idx)
        out[g] = (eta, reason, zero_pred, predict(fits[eta], test_idx) if eta > 0 else zero_pred)
    return out


def run_e6(campaign, calendar, *, schedule="alternative", workers=1, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, bootstrap_repetitions=2000,
           margin_pp=ADMISSIBLE_PP, min_band_fall=None):
    """`margin_pp` is the non-inferiority margin of H6b (2 pp, the default, for every run but the toy gate of
    protocol v11, which passes 1.0). `min_band_fall` (None by default) is the relative fall of the band-energy
    error H6a also requires (0.10 at the toy gate): when given, the record adds `relative_fall` and
    `min_band_fall` to H6a and the verdict needs the fall to reach it."""
    fit_kwargs = dict(fit_kwargs or {})
    inputs = declared_inputs(campaign, calendar, schedule)
    test_idx, val_idx = test_origins(campaign), origin_indices(campaign.splits, campaign.timestamps, "validation")
    test_block, val_block = campaign.blocks["test"], campaign.blocks["validation"]
    _contiguous(test_idx, test_block)
    _contiguous(val_idx, val_block)
    val_series = {g: np.asarray(campaign.groups[g])[val_block] for g in FOUR_GROUPS}
    draws = draw_seeds(seeds, repetitions)
    meas_win = {g: measured_windows(campaign.groups[g], test_idx) for g in FOUR_GROUPS}
    val_win = {g: measured_windows(campaign.groups[g], val_idx) for g in FOUR_GROUPS}
    arm_eta, arm_zero = {g: [] for g in FOUR_GROUPS}, {g: [] for g in FOUR_GROUPS}
    chosen = {g: [] for g in FOUR_GROUPS}
    reasons = {g: [] for g in FOUR_GROUPS}

    ctx = {"campaign": campaign, "inputs": inputs, "val_idx": val_idx, "test_idx": test_idx, "val_series": val_series,
           "val_win": val_win, "fit_kwargs": fit_kwargs}
    for out in map_draws(_e6_draw, ctx, draws, workers):
        for g in FOUR_GROUPS:
            eta, reason, zero_pred, eta_pred = out[g]
            chosen[g].append(eta if eta > 0 else None)
            reasons[g].append(reason)
            arm_zero[g].append(zero_pred)
            arm_eta[g].append(eta_pred)
    eta_arm = {g: np.asarray(v) for g, v in arm_eta.items()}
    zero_arm = {g: np.asarray(v) for g, v in arm_zero.items()}
    meas_series = {g: np.asarray(campaign.groups[g])[test_block] for g in FOUR_GROUPS}
    n = test_block.stop - test_block.start

    def band_by_group(arm):  # per draw, then averaged over the draws (draws without a measured band are skipped)
        return {g: float(np.nanmean([band_error(d.reshape(-1), meas_series[g]) for d in arm[g]])) for g in FOUR_GROUPS}

    def nr(arm):
        return float(np.mean([pooled_nrmse({g: arm[g][i] for g in FOUR_GROUPS}, meas_win) for i in range(len(draws))]))

    band_eta, band_zero = band_by_group(eta_arm), band_by_group(zero_arm)
    mean_pred = lambda arm: {g: arm[g].mean(axis=0).reshape(-1) for g in FOUR_GROUPS}
    pe, pz = mean_pred(eta_arm), mean_pred(zero_arm)
    rng = np.random.default_rng(6)
    d_band, d_nrmse = np.empty(bootstrap_repetitions), np.empty(bootstrap_repetitions)
    for r in range(bootstrap_repetitions):
        idx = block_resample(n, rng)
        be = np.nanmean([band_error(pe[g][idx], meas_series[g][idx]) for g in FOUR_GROUPS])
        bz = np.nanmean([band_error(pz[g][idx], meas_series[g][idx]) for g in FOUR_GROUPS])
        d_band[r] = be - bz
        d_nrmse[r] = (pooled_nrmse({g: pe[g][idx] for g in FOUR_GROUPS}, {g: meas_series[g][idx] for g in FOUR_GROUPS})
                      - pooled_nrmse({g: pz[g][idx] for g in FOUR_GROUPS}, {g: meas_series[g][idx] for g in FOUR_GROUPS}))
    p_a = float((np.sum(d_band >= 0) + 1) / (bootstrap_repetitions + 1))  # one-sided: eta lowers the band error
    dm_b = noninferiority_dm(eta_arm, zero_arm, meas_win, margin_pp=margin_pp)
    p_b = dm_b["p_value"] if dm_b["p_value"] is not None else 1.0  # an undefined test cannot establish non-inferiority
    adj_a, adj_b = holm([p_a, p_b])
    interval_a = [float(x) for x in np.quantile(d_band, [ALPHA / 2, 1 - ALPHA / 2])]
    interval_b = [float(x) for x in np.quantile(d_nrmse, [ALPHA / 2, 1 - ALPHA / 2])]
    h6b = bool(adj_b < ALPHA)
    any_admissible = any(e is not None for g in FOUR_GROUPS for e in chosen[g])
    nr_eta, nr_zero = nr(eta_arm), nr(zero_arm)
    band_zero_mean = float(np.mean(list(band_zero.values())))
    fall = float((band_zero_mean - np.mean(list(band_eta.values()))) / band_zero_mean) if band_zero_mean > 0 else float("nan")
    fall_ok = True if min_band_fall is None else bool(fall >= min_band_fall - 1e-12)  # a NaN fall (no measurable band) is not a fall
    gate_extra = {} if min_band_fall is None else {"relative_fall": fall, "min_band_fall": min_band_fall}
    return {
        "draws": draws, "eta_grid": ETA_GRID, "selected_eta": chosen, "selection_reasons": reasons,
        "band_detail": {arm: {g: band_metric.band_error(m[g], meas_series[g]) for g in FOUR_GROUPS} for arm, m in (("eta", pe), ("eta_zero", pz))},
        "arms": {"eta": {"band_error": float(np.mean(list(band_eta.values()))), "band_error_by_group": band_eta, "nrmse": nr_eta},
                 "eta_zero": {"band_error": float(np.mean(list(band_zero.values()))), "band_error_by_group": band_zero, "nrmse": nr_zero}},
        "H6a": {**gate_extra, "difference": float(np.nanmean([band_error(pe[g], meas_series[g]) for g in FOUR_GROUPS]) - np.nanmean([band_error(pz[g], meas_series[g]) for g in FOUR_GROUPS])), "difference_of_draw_means": float(np.mean(list(band_eta.values())) - np.mean(list(band_zero.values()))), "interval": interval_a, "p_value": p_a, "adjusted_p": adj_a},
        "H6b": {"test": "Diebold-Mariano non-inferiority on the daily origins", "statistic": dm_b["statistic"], "margin_factor": dm_b["margin_factor"], "difference_pp": nr_eta - nr_zero, "margin_pp": margin_pp, "interval": interval_b, "p_value": p_b, "adjusted_p": adj_b, "holds": h6b},
        "verdict": verdict(interval_a, h6b, any_admissible, fall_ok),
        "note": "the test block holds two Welch segments; H6a cannot exceed partially supported by design",
        "draws_by_arm": {"eta": eta_arm, "eta_zero": zero_arm},
    }
