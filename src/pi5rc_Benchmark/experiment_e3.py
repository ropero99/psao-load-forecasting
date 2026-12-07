"""Experiment E3 of protocol v08: ablation of the physics and the prior.

Five arms on the 48 test origins: (1) the full solved load, (2) a free output head, (3) the solved load
without the prior, (4) a single aggregate group instead of S, A, C and L, (5) the solved load with a single
damping (K_f replaced by K_c), read on the scheduled groups A and C only. The confirmatory family holds
H3a (full against free head), H3c (four groups against the aggregate) and H3d (full against single damping),
each judged by Diebold-Mariano on paired per-origin loss differentials with Holm over the three contrasts.
The prior is a DIAGNOSTIC outside the family: its error cost is NRMSE(with prior) minus NRMSE(without).
"""

from __future__ import annotations

import numpy as np

from pi5rc.forecast import forecast_origins, group_model
from pi5rc.groups import FOUR_GROUPS

from .baselines import HORIZON
from .diagnostics import (
    cv_ratio_interval,
    dispersion,
    free_head_predictions,
    hourly_acf,
    identifiability,
    identifiability_physical,
)
from .draws_exec import map_draws
from .experiments import (
    REGIMES,
    REPETITIONS,
    SEEDS,
    declared_inputs,
    draw_seeds,
    fit_physics,
    measured_windows,
    physics_predictions,
    test_origins,
)
from .stats import dm_hln, holm, moving_block_interval, nrmse, pooled_nrmse

PRIOR_DIAGNOSTIC_TOLERANCE = 2.0  # percentage points of NRMSE (absolute), declared before the first run
ALPHA = 0.05
SCHEDULE_LAG = 24  # hours: the schedule lag of the residual autocorrelation reported per arm (v17 E3, secondary measure)
IDENTIFIABILITY_RULES = ("any", "physical")


def schedule_lag_acf(draws, meas):
    """Autocorrelation at SCHEDULE_LAG of the hourly residual of one arm on the test windows: the measured windows minus
    the arm's forecast averaged over its draws (`draws` of shape (draws, origins, horizon), or (origins, horizon) for a
    deterministic arm), the windows laid end to end (the daily origins tile the test block). None when undefined."""
    pred = np.asarray(draws, float)
    if pred.ndim == 3:
        pred = pred.mean(axis=0)
    residual = (np.asarray(meas, float) - pred).reshape(-1)
    try:
        return hourly_acf(residual, SCHEDULE_LAG)
    except ValueError:
        return None


def _weight_selection(fits, grid):
    sel = np.array([f.get("selected_mu", np.nan) for f in fits], float)  # a failed fit selected no weight
    return {"selected": sel.tolist(), "fraction_smallest": float(np.mean(sel == min(grid))), "fraction_largest": float(np.mean(sel == max(grid)))}


def contrast_values(left, right, meas):
    """Per-origin loss differential with draws averaged within each origin: left minus right."""
    return np.mean(np.sum((left - meas) ** 2, axis=2) - np.sum((right - meas) ** 2, axis=2), axis=0)


def contrast_row(d, *, repetitions, seed):
    statistic, p = dm_hln(d, 1)
    interval = moving_block_interval(d, block=min(7, len(d)), repetitions=repetitions, alpha=ALPHA, seed=seed)
    return {"mean_differential": float(d.mean()), "statistic": statistic, "p_value": p, "interval": interval}


def verdict(row, per_group, identifiable=True, alpha=ALPHA, margin_pp=None, spanning_inconclusive=False):
    """Protocol v08 rule for H3a, H3c and H3d: supported when the adjusted criterion is met (adjusted p below
    alpha and the interval of the left-minus-right differential entirely below zero); partially supported
    when it holds for one group only; not supported when the criterion fails; inconclusive when an arm
    cannot be identified.

    `margin_pp` (toy gate of protocol v11, None everywhere else): the criterion also needs the row's `gain_pp`
    (the NRMSE of the right arm minus that of the left arm, in points) to reach the margin.

    `spanning_inconclusive` (v17, E3.d, the campus runner): a contrast neither supported nor partially supported whose
    interval of the mean loss differential spans zero is inconclusive instead of not supported."""
    if not identifiable:
        return "inconclusive"
    margin_ok = lambda r: margin_pp is None or (r.get("gain_pp") is not None and r["gain_pp"] >= margin_pp)
    adjusted = row.get("adjusted_p")
    if adjusted is not None and adjusted < alpha and row["interval"][1] < 0 and margin_ok(row):
        return "supported"
    holds = [g for g, r in per_group.items() if r["p_value"] is not None and r["p_value"] < alpha and r["interval"][1] < 0 and margin_ok(r)]
    if len(holds) == 1:
        return "partially supported"
    if spanning_inconclusive and row["interval"][0] <= 0 <= row["interval"][1]:
        return "inconclusive"
    return "not supported"


def gain_pp(left_draws, right_draws, meas):
    """NRMSE of the right arm minus that of the left arm (points; positive when the left arm is better), each the
    mean over its draws of the NRMSE of a draw. Draws have shape (draws, origins, horizon)."""
    return float(np.mean([nrmse(r, meas) for r in right_draws]) - np.mean([nrmse(l, meas) for l in left_draws]))


def _mean_pooled(arm, groups, meas):
    groups = list(groups)
    return float(np.mean([pooled_nrmse({g: arm[g][i] for g in groups}, {g: meas[g] for g in groups}) for i in range(len(arm[groups[0]]))]))


def _group_contrasts(left, right, meas, groups, *, repetitions, seed, margin_pp=None):
    out = {g: contrast_row(contrast_values(left[g], right[g], meas[g]), repetitions=repetitions, seed=seed) for g in groups}
    if margin_pp is not None:
        for g in groups:
            out[g]["gain_pp"] = gain_pp(left[g], right[g], meas[g])
    return out


def aggregate_inputs(campaign, inputs):
    """The single aggregate group: the sum of the four series, o_k = 1 (some group is always conditioned) and
    the sum of the four auxiliary constants."""
    series = sum(campaign.groups[g] for g in FOUR_GROUPS)
    occupancy = np.ones(series.shape, dtype=int)
    return series, occupancy, float(sum(inputs["auxiliary"].values()))


def _e3_draw(ctx, draw):
    """One draw of E3: the full, the prior-free and the single-damping fits and forecasts, and the aggregate
    arm. Module level so a spawned worker can run it."""
    from .fit_cache import cached_fit_group as fit_group

    campaign, inputs, origins, fit_kwargs, scheduled = ctx["campaign"], ctx["inputs"], ctx["origins"], ctx["fit_kwargs"], ctx["scheduled"]
    agg_series, agg_occ, agg_aux = ctx["aggregate"]
    seed = draw["effective_seed"]
    full = fit_physics(campaign, inputs, seed, **fit_kwargs)
    no_prior = fit_physics(campaign, inputs, seed, **{**fit_kwargs, "mu_grid": (0.0,)})
    single = {g: fit_group(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], campaign.blocks,
                           auxiliary=inputs["auxiliary"][g], seed=seed, single_damping=True, **fit_kwargs)
              for g in scheduled}
    pred = {"full": physics_predictions(campaign, inputs, full, origins), "no_prior": physics_predictions(campaign, inputs, no_prior, origins)}
    sd_pred = physics_predictions(campaign, inputs, {**full, **single}, origins, single_damping=False)
    for g in single:
        sd_pred[g] = forecast_origins(single[g]["theta"], single[g]["psi"], campaign.outdoor, inputs["occupancy"][g], origins,
                                      auxiliary=inputs["auxiliary"][g], single_damping=True)
    pred["single_damping"] = sd_pred
    cap = {} if ctx.get("aggregate_a_cap") is None else {"a_max": ctx["aggregate_a_cap"]}  # the aggregate fit only (S14)
    agg_fit = fit_group(agg_series, campaign.outdoor, agg_occ, campaign.blocks, auxiliary=agg_aux, seed=seed, n_groups=1, **cap, **fit_kwargs)
    fitted_train = group_model(agg_fit["theta"], agg_fit["psi"], campaign.outdoor, agg_occ, auxiliary=agg_aux)["energy"][campaign.blocks["train"]]
    return {"fits": {"full": full, "no_prior": no_prior, "single_damping": single, "aggregate": agg_fit}, "pred": pred,
            "aggregate": forecast_origins(agg_fit["theta"], agg_fit["psi"], campaign.outdoor, agg_occ, origins, auxiliary=agg_aux),
            "aggregate_train": float(np.mean(fitted_train)), "aggregate_a": float(agg_fit["parameters"]["a"])}


def level_diagnostic(agg, four_group, meas_sum, *, train_level):
    """The level of the aggregate arm beside the measured level on the test windows (E3.c, v09): the report
    states the cause of the over-prediction from this record. `agg` has shape (draws, origins, horizon),
    `four_group` is the sum of the four-group arm in the same shape, `train_level` holds the fitted and the
    measured mean of the aggregate series over the training block, to tell a fit bias from a test-block
    shift. The 5 per cent threshold only labels where the bias lies; it is not a test."""
    measured = float(np.mean(meas_sum))
    train_ratio = float(train_level["fitted"] / train_level["measured"])
    ratio = float(np.mean(agg) / measured)
    return {
        "measured_mean_kwh": measured,
        "aggregate_mean_kwh": float(np.mean(agg)),
        "aggregate_over_measured": ratio,
        "four_group_mean_kwh": float(np.mean(four_group)),
        "four_group_over_measured": float(np.mean(four_group) / measured),
        "train_fitted_over_measured": train_ratio,
        "bias_is_in_the_test_block": bool(abs(ratio - 1) > 0.05 and abs(train_ratio - 1) <= 0.05),
    }


def run_e3(campaign, calendar, *, schedule="alternative", workers=1, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, bootstrap_repetitions=2000, margin_pp=None, aggregate_a_cap=None,
           identifiability_rule="any", e3d_spanning_inconclusive=False, extended_report=False):
    """`margin_pp` is None for every run but the toy gate of protocol v11, which passes 1.0: the contrasts then also
    record their gain in NRMSE points (`gain_pp`, `margin_pp`) and each verdict needs the gain to reach the margin.

    `aggregate_a_cap` is None for every run but the toy gate (S14), which passes 0.97: it caps the emitter retention `a`
    of the AGGREGATE arm fit only (the four-group arms are untouched). The aggregate forecast restarts its state on a
    168 h context, which does not converge when the fit lands at a ~ 0.997 (time constant ~ 312 h) and over-predicts
    about 1.5 times; the cap leaves the validation loss equal. The cap used and the fitted retentions are recorded.

    Level C of protocol v17 (odd/tasks/campus-v17.md; passed by the campus runner only, the defaults leave every other
    record as it was): `identifiability_rule='physical'` reads the rule of v17 E3 (`diagnostics.identifiability_physical`:
    the physical parameters only, C_m with its absolute tolerance) and makes each contrast inconclusive when either of
    its arms cannot be identified (E3.c: the aggregate, E3.d: the single damping in A and C); `e3d_spanning_inconclusive`
    reads E3.d as inconclusive when its interval spans zero; `extended_report` adds the residual autocorrelation at the
    schedule lag of every arm and the selected weight of every arm that carries the prior."""

    if identifiability_rule not in IDENTIFIABILITY_RULES:
        raise ValueError(f"identifiability_rule must be one of {IDENTIFIABILITY_RULES}")
    fit_kwargs = dict(fit_kwargs or {})
    inputs = declared_inputs(campaign, calendar, schedule)
    origins = test_origins(campaign)
    draws = draw_seeds(seeds, repetitions)
    scheduled = REGIMES["scheduled"]
    arms = {name: {g: [] for g in FOUR_GROUPS} for name in ("full", "no_prior", "single_damping")}
    agg_train, agg_a = [], []
    agg_draws, fits = [], {"full": {g: [] for g in FOUR_GROUPS}, "no_prior": {g: [] for g in FOUR_GROUPS}}
    other_fits = {"single_damping": {g: [] for g in scheduled}, "aggregate": {"aggregate": []}}
    agg_series, agg_occ, agg_aux = aggregate_inputs(campaign, inputs)
    free = {g: free_head_predictions(campaign.groups[g], campaign.outdoor, inputs["occupancy"][g], campaign.blocks["train"]) for g in FOUR_GROUPS}
    free_windows = {g: np.stack([free[g][o : o + HORIZON] for o in origins]) for g in FOUR_GROUPS}
    ctx = {"campaign": campaign, "inputs": inputs, "origins": origins, "fit_kwargs": fit_kwargs, "scheduled": scheduled,
           "aggregate": (agg_series, agg_occ, agg_aux), "aggregate_a_cap": aggregate_a_cap}
    for out in map_draws(_e3_draw, ctx, draws, workers):
        for name in ("full", "no_prior"):
            for g in FOUR_GROUPS:
                arms[name][g].append(out["pred"][name][g])
                fits[name][g].append(out["fits"][name][g])
        for g in FOUR_GROUPS:
            arms["single_damping"][g].append(out["pred"]["single_damping"][g])
        for g in scheduled:
            other_fits["single_damping"][g].append(out["fits"]["single_damping"][g])
        other_fits["aggregate"]["aggregate"].append(out["fits"]["aggregate"])
        agg_draws.append(out["aggregate"])
        agg_train.append(out["aggregate_train"])
        agg_a.append(out["aggregate_a"])
    draws_by_arm = {name: {g: np.asarray(v) for g, v in per.items()} for name, per in arms.items()}
    meas = {g: measured_windows(campaign.groups[g], origins) for g in FOUR_GROUPS}
    meas_sum = sum(meas.values())
    agg = np.asarray(agg_draws)
    full_sum = sum(draws_by_arm["full"][g] for g in FOUR_GROUPS)
    free_b = {g: free_windows[g][None, :, :] for g in FOUR_GROUPS}
    # H3a: all four groups, full against the free head; H3c: summed series; H3d: groups A and C.
    h3a_groups = _group_contrasts(draws_by_arm["full"], free_b, meas, FOUR_GROUPS, repetitions=bootstrap_repetitions, seed=1, margin_pp=margin_pp)
    d_a = sum(contrast_values(draws_by_arm["full"][g], free_b[g], meas[g]) for g in FOUR_GROUPS)
    d_c = contrast_values(full_sum, agg, meas_sum)
    h3d_groups = _group_contrasts(draws_by_arm["full"], draws_by_arm["single_damping"], meas, scheduled, repetitions=bootstrap_repetitions, seed=3, margin_pp=margin_pp)
    d_d = sum(contrast_values(draws_by_arm["full"][g], draws_by_arm["single_damping"][g], meas[g]) for g in scheduled)
    rows = {"H3a": contrast_row(d_a, repetitions=bootstrap_repetitions, seed=1),
            "H3c": contrast_row(d_c, repetitions=bootstrap_repetitions, seed=2),
            "H3d": contrast_row(d_d, repetitions=bootstrap_repetitions, seed=3)}
    usable = [k for k, r in rows.items() if r["p_value"] is not None]
    for k, a in zip(usable, holm([rows[k]["p_value"] for k in usable])):
        rows[k]["adjusted_p"] = a
    if margin_pp is not None:
        gains = {"H3a": _mean_pooled(free_b, FOUR_GROUPS, meas) - _mean_pooled(draws_by_arm["full"], FOUR_GROUPS, meas),
                 "H3c": float(np.mean([nrmse(a, meas_sum) for a in agg]) - np.mean([nrmse(f, meas_sum) for f in full_sum])),
                 "H3d": _mean_pooled(draws_by_arm["single_damping"], scheduled, meas) - _mean_pooled(draws_by_arm["full"], scheduled, meas)}
        for k, gain in gains.items():
            rows[k].update(gain_pp=float(gain), margin_pp=margin_pp)
    if identifiability_rule == "physical":
        ident = {name: identifiability_physical(per) for name, per in ({**fits, **other_fits}).items()}
        ok_full = all(v["identifiable"] for v in ident["full"].values())
        ok_h3c = ok_full and ident["aggregate"]["aggregate"]["identifiable"]
        ok_h3d = all(ident["full"][g]["identifiable"] and ident["single_damping"][g]["identifiable"] for g in scheduled)
    else:
        ident = {"full": identifiability(fits["full"]), "no_prior": identifiability(fits["no_prior"])}
        ok_full = ok_h3c = all(v["identifiable"] for v in ident["full"].values())
        ok_h3d = all(ident["full"][g]["identifiable"] for g in scheduled)
    h3c_groups = {"pooled": rows["H3c"]}
    verdicts = {
        "H3a": verdict(rows["H3a"], h3a_groups, ok_full, margin_pp=margin_pp),
        "H3c": verdict(rows["H3c"], h3c_groups, ok_h3c, margin_pp=margin_pp),
        "H3d": verdict(rows["H3d"], h3d_groups, ok_h3d, margin_pp=margin_pp, spanning_inconclusive=e3d_spanning_inconclusive),
    }
    per_draw = lambda arm: [pooled_nrmse({g: draws_by_arm[arm][g][i] for g in FOUR_GROUPS}, meas) for i in range(len(draws))]
    nr_full, nr_np = float(np.mean(per_draw("full"))), float(np.mean(per_draw("no_prior")))
    cost = nr_full - nr_np
    d_prior = contrast_values(sum(draws_by_arm["full"][g] for g in FOUR_GROUPS), sum(draws_by_arm["no_prior"][g] for g in FOUR_GROUPS), meas_sum)
    taus = {g: cv_ratio_interval(fits["no_prior"][g], fits["full"][g], seed=5) if len(draws) > 1 else None for g in FOUR_GROUPS}
    for g, value in taus.items():  # the fits are shared by the draws, so the dispersion across seeds is zero and the ratio undefined
        if not isinstance(value, dict) or value.get("ratio") is None:
            taus[g] = {"applicable": False, "ratio": None, "interval": None,
                       "reason": "the physics fit is deterministic across the draws (protocol v10, Scale and placement): the coefficient of variation of tau across seeds is zero in both arms and their ratio is undefined; the seed spread is in the E0 record"}
    weights = {g: {"selected": [f["selected_mu"] for f in fits["full"][g]]} for g in FOUR_GROUPS}
    grid = fit_kwargs.get("mu_grid") or fits["full"]["S"][0]["mu_grid"]
    for g in FOUR_GROUPS:
        sel = np.array(weights[g]["selected"], float)
        weights[g]["fraction_smallest"] = float(np.mean(sel == min(grid)))
        weights[g]["fraction_largest"] = float(np.mean(sel == max(grid)))
    scores = {
        "full": nr_full, "no_prior": nr_np,
        "free_head": float(pooled_nrmse(free_windows, meas)),
        "aggregate": float(np.mean([nrmse(a, meas_sum) for a in agg])),
        "single_damping_scheduled": float(np.mean([pooled_nrmse({g: draws_by_arm["single_damping"][g][i] for g in scheduled}, {g: meas[g] for g in scheduled}) for i in range(len(draws))])),
        "full_scheduled": float(np.mean([pooled_nrmse({g: draws_by_arm["full"][g][i] for g in scheduled}, {g: meas[g] for g in scheduled}) for i in range(len(draws))])),
    }
    reading_extra = {}
    prior_extra = {}
    if identifiability_rule != "any" or e3d_spanning_inconclusive:
        reading_extra["reading"] = {"identifiability_rule": identifiability_rule, "e3d_spanning_inconclusive": bool(e3d_spanning_inconclusive)}
    if extended_report:
        prior_extra["weight_selection_by_arm"] = {
            "full": weights,
            "single_damping": {g: _weight_selection(other_fits["single_damping"][g], grid) for g in scheduled},
            "aggregate": {"aggregate": _weight_selection(other_fits["aggregate"]["aggregate"], grid)},
        }
        reading_extra["residual_acf_schedule_lag"] = {
            **{name: {g: schedule_lag_acf(draws_by_arm[name][g], meas[g]) for g in FOUR_GROUPS} for name in ("full", "no_prior")},
            "free_head": {g: schedule_lag_acf(free_windows[g], meas[g]) for g in FOUR_GROUPS},
            "single_damping": {g: schedule_lag_acf(draws_by_arm["single_damping"][g], meas[g]) for g in scheduled},
            "aggregate": {"sum": schedule_lag_acf(agg, meas_sum)},
        }
        reading_extra["residual_acf_lag_hours"] = SCHEDULE_LAG
    return {
        **reading_extra,
        "draws": draws, "origins": origins, "scores": scores, "contrasts": rows, "verdicts": verdicts,
        "per_group": {"H3a": h3a_groups, "H3d": h3d_groups},
        "prior_diagnostic": {
            "error_cost_pp": cost, "tolerance_pp": PRIOR_DIAGNOSTIC_TOLERANCE, "acceptable": bool(cost <= PRIOR_DIAGNOSTIC_TOLERANCE),
            "differential": contrast_row(d_prior, repetitions=bootstrap_repetitions, seed=4),
            "dispersion_with_prior": dispersion(fits["full"]), "dispersion_without_prior": dispersion(fits["no_prior"]),
            "tau_cv_ratio_without_over_with": taus, "weight_selection": weights, **prior_extra,
            "reference": "NRMSE(with prior) minus NRMSE(without prior); a positive cost is a higher error with the prior",
        },
        "identifiability": ident,
        "aggregate_level": level_diagnostic(
            agg, full_sum, meas_sum,
            train_level={"fitted": float(np.mean(agg_train)), "measured": float(np.mean(agg_series[campaign.blocks["train"]]))}),
        "aggregate_a_cap": aggregate_a_cap, "aggregate_a_fitted": agg_a,
        "draws_by_arm": {**draws_by_arm, "free_head": free_windows, "aggregate": agg},
    }
