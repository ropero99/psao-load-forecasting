"""New arms of the toy comparison table (protocol v13, S18 and S19 of the toy-gate task).

They run INSIDE E7 (`run_e7(..., comparison={"truth": ..., "aggregate_a_cap": ...})`), so they share the grouped hybrid's
draws, effective seeds, origins, frozen physics fits and corrector settings; with `comparison=None` E7 never touches this
module and its record is unchanged.

- AGGREGATE PHYSICS: the one-group 5R1C of E3.c fitted to the sum of the four series (o_k = 1, the sum of the four auxiliary
  constants), with the same emitter-retention cap `aggregate_a_cap` (S14).
- AGGREGATE HYBRID: that physics plus the SAME bounded corrector of E7 (architecture, bound beta of the mean hourly training
  energy of the aggregate series, Huber threshold, weight decay, validation gate and tolerance, exogenous inputs only, two
  stages: frozen physics first, corrector second), trained on the aggregate series.
- TRUE-PARAMETER ARM (toy only, oracle): the 5R1C of each group with the generating parameters `truth["parameters"]`, NOT
  fitted, on the declared inputs (schedule o_k and auxiliary consumption) and origins of the physics arm. The fitted model
  states its mass temperature through an affine EMITTER filter whose four coefficients are not parameters of the generator
  (a start from the true parameters alone scores 100 % NRMSE or worse), so the oracle uses the 5R1C balance itself
  (`simulate`, Eqs. 1-15) with the true parameters, which carries its own mass dynamics: each 24 h window is run over the
  168 h context before its origin from the outdoor temperature at the start of the context, as the forecast of the physics
  arm restarts its state. Deterministic, 0 identified parameters, tau error 0 by construction.
- TAU readings: the grouped fits against the true tau of each group, and the aggregate fit against the energy-weighted mean of
  the true taus (weights = mean hourly energy of each group in the training block), a DECLARED CONVENTION and a diagnostic.

Every arm is scored on the SUMMED series with one definition: the NRMSE of the (draws x origins x 24) windows summed over the
groups (the aggregate arms forecast the sum directly), against the summed measured windows on the same origins, averaged over
draws (the definition of E3.c).
"""

from __future__ import annotations

import numpy as np

from pi5rc.corrector import apply_corrector, fit_group_corrector
from pi5rc.corrector_ref import BETA, COLUMNS, HIDDEN, build_features
from pi5rc.cop import COP_0, electrical_power_constant
from pi5rc.energy import hourly_energy
from pi5rc.fit_real import PARAMETER_ORDER
from pi5rc.forecast import CONTEXT, HORIZON, make_parameters
from pi5rc.groups import FOUR_GROUPS
from pi5rc.loss_prior import time_constant
from pi5rc.schedule import F_AIR, T_OCC
from pi5rc.simulate import simulate

from .experiments import REGIMES, measured_windows, score
from .stats import holm, nrmse

GROUPS = tuple(FOUR_GROUPS)
AT_BOUND_FRACTION = 0.99
MARGIN_PP = 1.0  # S18: the declared margin of the grouped-versus-aggregate contrast
SUMMED_SERIES_DEFINITION = (
    "NRMSE on the summed series: 100 x RMSE / mean of the measured sum over the groups, on the same test origins and 24 h windows "
    "for every arm; the grouped arms are summed over the four groups, the aggregate arms forecast the sum directly; "
    "mean over the draws of the NRMSE of each draw"
)
TAU_CONVENTION = (
    "Aggregate tau reading (declared convention, diagnostic): tau of the aggregate fit against the energy-weighted mean of the "
    "true taus of the four groups, with weights equal to the mean hourly energy of each group in the training block; "
    "relative error |tau_hat - tau_weighted| / tau_weighted; it carries no threshold and no verdict"
)
TRUE_ARM_CONVENTION = (
    "True generating parameters of each group, not fitted; declared inputs (o_k, auxiliary consumption) and origins of the "
    "physics arm; the mass dynamics are those of the 5R1C balance itself (simulate) from the true parameters, so no emitter "
    "coefficients are needed (the emitter filter of the fitted model has no counterpart in the generator); each window restarts "
    "its state on the 168 h context before the origin; deterministic, identified parameters 0, tau error 0 by construction"
)
DIRECTION = "the grouped hybrid has a lower summed-series NRMSE than the aggregate hybrid (margin 1 pp); outcome not asserted"


def corrector_parameter_count():
    """Weights and biases of the corrector network: len(COLUMNS) inputs, the hidden layers, one output."""
    sizes = [len(COLUMNS), *HIDDEN, 1]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def time_constant_of(theta):
    return float(time_constant(make_parameters(theta)))


def validate(comparison):
    """The options of the comparison, with the true parameters mandatory (the tau readings and the oracle arm read them)."""
    if not comparison or comparison.get("truth") is None:
        raise ValueError("comparison needs the true parameters of the toy world under 'truth' (truth['parameters'])")
    missing = [g for g in GROUPS if g not in comparison["truth"]]
    if missing:
        raise ValueError(f"comparison truth lacks the groups {missing}")
    return {"truth": {g: np.asarray(comparison["truth"][g], float) for g in GROUPS}, "aggregate_a_cap": comparison.get("aggregate_a_cap")}


def aggregate_draw(campaign, inputs, origins, *, seed, a_cap, fit_kwargs, corrector_kwargs, end):
    """One draw of the aggregate physics and aggregate hybrid arms: fit on the summed series (same call as E3.c), freeze, train
    and gate the corrector on the aggregate series, forecast the origins."""
    from .experiment_e3 import aggregate_inputs
    from .experiment_e7 import train_physics, window_features
    from .fit_cache import cached_fit_group

    series, occupancy, auxiliary = aggregate_inputs(campaign, inputs)
    cap = {} if a_cap is None else {"a_max": a_cap}
    fit = cached_fit_group(series, campaign.outdoor, occupancy, campaign.blocks, auxiliary=auxiliary, seed=seed, n_groups=1, **cap, **fit_kwargs)
    if "theta" not in fit:
        raise ValueError("The fit of the aggregate group failed and has no parameters")
    measured = np.asarray(series, float)
    run = train_physics(fit["theta"], fit["psi"], campaign, occupancy, auxiliary, end)
    x = build_features(campaign.timestamps[:end], campaign.outdoor[:end], occupancy[:end], run)
    hybrid = fit_group_corrector(run["energy"], measured[:end], x, campaign.blocks, seed=seed, **corrector_kwargs)
    physics_w, hybrid_w, hit = [], [], []
    for o in origins:
        xw, ew = window_features(fit["theta"], fit["psi"], campaign, occupancy, auxiliary, o)
        physics_w.append(ew)
        hybrid_w.append(apply_corrector(hybrid, xw, ew))
        hit.append(np.abs(hybrid_w[-1] - ew) >= AT_BOUND_FRACTION * hybrid["s"])
    return {"physics": np.array(physics_w), "hybrid": np.array(hybrid_w), "kept": bool(hybrid["kept"]), "bound_s": float(hybrid["s"]),
            "at_bound": float(np.mean(hit)) if hybrid["kept"] else 0.0, "a": float(fit["parameters"]["a"]),
            "tau_hat": time_constant_of(fit["theta"]),
            "nrmse_physics_validation": float(hybrid["nrmse_physics_validation"]), "nrmse_hybrid_validation": float(hybrid["nrmse_hybrid_validation"])}


def draw(ctx, fits, seed):
    """The comparison part of one E7 draw: the aggregate arms and the tau of each grouped fit (the fits are those of the draw)."""
    comparison = ctx["comparison"]
    out = aggregate_draw(ctx["campaign"], ctx["inputs"], ctx["origins"], seed=seed, a_cap=comparison["aggregate_a_cap"],
                         fit_kwargs=ctx["fit_kwargs"], corrector_kwargs=ctx["corrector_kwargs"], end=ctx["end"])
    out["grouped_tau"] = {g: time_constant_of(fits[g]["theta"]) for g in GROUPS}
    return out


def true_parameter_window(theta, outdoor, occupancy, origin, *, auxiliary):
    """Energy over [origin, origin + 24) of the 5R1C balance with the true parameters, run from the 168 h context before the
    origin (initial mass temperature = outdoor temperature at the start of the context, as the generator starts)."""
    start, end = origin - CONTEXT, origin + HORIZON
    if start < 0 or end > len(outdoor):
        raise ValueError("The origin needs a full context window before it and a full horizon after it")
    occ = np.asarray(occupancy, float)[start:end]
    sim = simulate(make_parameters(theta), np.asarray(outdoor, float)[start:end], occ, occ.astype(bool), initial_mass=float(outdoor[start]),
                   air_fraction=F_AIR, occupied=T_OCC, setback=T_OCC, capacity=1e9, cop_map=lambda te, plr: COP_0,
                   auxiliary=auxiliary, dt=1.0, seed=0, noise_std=0.0)
    load = sim.load * np.minimum(occ, 1.0)  # a shifted schedule edge conditions that fraction of the hour, as in group_model
    return hourly_energy(electrical_power_constant(load, COP_0, auxiliary), 1.0)[CONTEXT:]


def true_parameter_forecasts(campaign, inputs, truth, origins):
    """The oracle arm: per group, forecasts of shape (origins, 24) from the generating parameters, no fit."""
    return {g: np.array([true_parameter_window(np.asarray(truth[g], float), campaign.outdoor, inputs["occupancy"][g], o, auxiliary=inputs["auxiliary"][g])
                         for o in origins]) for g in GROUPS}


def _mean_nrmse(draws, meas):
    return float(np.mean([nrmse(d, meas) for d in draws]))


def summarize(campaign, inputs, origins, draws_by_arm, outputs, comparison, *, bootstrap_repetitions):
    """The `comparison` block of the E7 record from the per-draw outputs of `draw` and the grouped arms of the same run."""
    from .experiment_e3 import contrast_row, contrast_values, aggregate_inputs

    truth, n = comparison["truth"], len(outputs)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in GROUPS}
    meas_sum = sum(meas.values())
    agg_physics = np.stack([o["physics"] for o in outputs])
    agg_hybrid = np.stack([o["hybrid"] for o in outputs])
    true_forecast = true_parameter_forecasts(campaign, inputs, truth, origins)
    true_draws = {g: np.stack([true_forecast[g]] * n) for g in GROUPS}
    true_sum = sum(true_draws.values())
    grouped = {name: sum(draws_by_arm[name][g] for g in GROUPS) for name in ("physics", "hybrid")}
    summed = {"physics_grouped": _mean_nrmse(grouped["physics"], meas_sum), "hybrid_grouped": _mean_nrmse(grouped["hybrid"], meas_sum),
              "physics_aggregate": _mean_nrmse(agg_physics, meas_sum), "hybrid_aggregate": _mean_nrmse(agg_hybrid, meas_sum),
              "true_parameter": _mean_nrmse(true_sum, meas_sum)}
    row = contrast_row(contrast_values(grouped["hybrid"], agg_hybrid, meas_sum), repetitions=bootstrap_repetitions, seed=10)
    if row["p_value"] is not None:
        row["adjusted_p"] = holm([row["p_value"]])[0]
    row.update(gain_pp=summed["hybrid_aggregate"] - summed["hybrid_grouped"], margin_pp=MARGIN_PP, direction=DIRECTION,
               family="one contrast in this run (Holm over a family of one)")
    train = campaign.blocks["train"]
    series, _, _ = aggregate_inputs(campaign, inputs)
    weights = {g: float(np.asarray(campaign.groups[g], float)[train].mean()) for g in GROUPS}
    true_tau = {g: time_constant_of(truth[g]) for g in GROUPS}
    weighted = sum(weights[g] * true_tau[g] for g in GROUPS) / sum(weights.values())
    grouped_tau = {}
    for g in GROUPS:
        hat = float(np.mean([o["grouped_tau"][g] for o in outputs]))
        grouped_tau[g] = {"tau_hat": hat, "tau_true": true_tau[g], "relative_error": abs(hat - true_tau[g]) / true_tau[g]}
    agg_hat = float(np.mean([o["tau_hat"] for o in outputs]))
    return {
        "origins": origins,
        "summed_series_definition": SUMMED_SERIES_DEFINITION,
        "nrmse_summed": summed,
        "horizon_note": "every arm here reads exogenous inputs only, so its 24 h windows are the same at 1 h and at 24 h",
        "aggregate_a_cap": comparison["aggregate_a_cap"], "aggregate_a_fitted": [o["a"] for o in outputs],
        "aggregate_hybrid": {"bound_s": outputs[0]["bound_s"], "beta": BETA, "gate_kept_fraction": float(np.mean([o["kept"] for o in outputs])),
                             "hours_at_bound_fraction": float(np.mean([o["at_bound"] for o in outputs])),
                             "nrmse_validation_physics": float(np.mean([o["nrmse_physics_validation"] for o in outputs])),
                             "nrmse_validation_hybrid": float(np.mean([o["nrmse_hybrid_validation"] for o in outputs])),
                             "aggregate_mean_training_energy_kwh": float(np.asarray(series, float)[train].mean())},
        "contrast_grouped_vs_aggregate_hybrid": row,
        "true_parameter": {"fitted": False, "identified_parameters": 0, "trainable_parameters": 0, "convention": TRUE_ARM_CONVENTION,
                           "scores": score({"true_parameter": true_draws}, campaign, origins)["true_parameter"],
                           "tau_relative_error": {g: abs(time_constant_of(truth[g]) - true_tau[g]) / true_tau[g] for g in GROUPS}},
        "tau": {"grouped": grouped_tau,
                "aggregate": {"tau_hat": agg_hat, "tau_true_energy_weighted": float(weighted), "weights_kwh": weights,
                              "relative_error": abs(agg_hat - weighted) / weighted, "diagnostic": True, "convention": TAU_CONVENTION},
                "regimes": {name: list(members) for name, members in REGIMES.items()}},
        "parameter_counts": {"physics_identified_per_group": len(PARAMETER_ORDER), "corrector_trainable_per_group": corrector_parameter_count(),
                             "groups": len(GROUPS), "aggregate_groups": 1, "true_parameter_identified": 0},
        "draws": {"aggregate_physics": agg_physics, "aggregate_hybrid": agg_hybrid, "true_parameter": true_draws, "true_parameter_sum": true_sum},
    }
