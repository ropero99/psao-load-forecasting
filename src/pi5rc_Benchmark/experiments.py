"""Shared machinery of the experiments E1 to E7 (protocol v08).

Declared inputs of each group (o_k and auxiliary consumption), seeded draws, the fits and forecasts of
the physics arm, the baselines, and the evaluation per group, per regime and pooled. Nothing here reads
the test block except to score forecasts that were produced without it.
"""

from __future__ import annotations

import numpy as np

from pi5rc.cop import auxiliary_always_conditioned, auxiliary_from_off_hours
from .fit_cache import cached_fit_group as fit_group
from pi5rc.forecast import forecast_origins
from pi5rc.fit_real import PARAMETER_ORDER
from pi5rc.groups import FOUR_GROUPS
from pi5rc.occupancy import build_occupancy

from .baselines import HORIZON, fit_predict_dlinear, fit_predict_lightgbm, persistence
from .alt_schedule import build_alternative_occupancy
from .draws_exec import map_draws
from .mlp_data_only import fit_predict_mlp_simple, trainable_parameter_count
from .reference_arms import fit_profile, profile_predictions, seasonal_naive_predictions
from .splits import origin_indices
from .stats import compare_draws, dm_hln, holm, moving_block_interval, nrmse, paired_draw_differential, pooled_nrmse

SEEDS = (42, 1337, 2026, 9999)
REPETITIONS = 5
REGIMES = {"scheduled": ("A", "C"), "always_conditioned": ("S", "L")}
BASELINES = ("persistence", "lightgbm", "dlinear")
MLP_SIMPLE = "mlp_data_only_simple"  # v11: the simple data-only MLP of E1/E2, opt-in through `baselines`; not E7's "mlp_data_only"
REFERENCE_ARMS = ("profile_cubic", "seasonal_naive_168")  # v09: internal arms of the confirmatory family
SCHEDULES = ("nominal", "alternative")
H1_ALPHA = 0.05
DESCRIPTIVE_BELOW = 20  # S20(a): fewer test origins than this and the significance tests are descriptive only
HOLM_FAMILIES = ("joint", "regime")  # regime_significance: one family over every regime-by-comparator test, or one per regime (v17)
ORIGIN_HELD_ARM = "physics_origin_held"  # the physics with the origin-hour outdoor temperature held over the horizon (sensitivity)

# What each black-box arm reads, per mode (v17 E1: "the run record lists the inputs of every black-box arm before the first
# fit"); the text follows `baselines` and `mlp_data_only`, which are the code that builds those inputs.
BLACKBOX_INPUTS = {
    "one_step": {
        "persistence": "the consumption of the group at the previous hour",
        "lightgbm": "the consumption of the group up to the hour before the target (its last three values, the same hour yesterday and last week, the mean of the last 24 hours), the outdoor temperature at the target hour and at the last known hour, the step and a calendar encoding (hour of day and weekday) of the target hour",
        "dlinear": "the 168 hours of consumption of the group before the target hour; no temperature and no calendar",
        MLP_SIMPLE: "the 168 hours of consumption of the group before the target hour and the outdoor temperature at the target hour; no calendar encoding, no schedule indicator o_k (DLinear receives neither), no physics output and no other circuit",
    },
    "day_ahead": {
        "persistence": "the consumption of the group at the same hour of the previous day",
        "lightgbm": "the consumption of the group up to the origin (its last three values, the same hour yesterday and last week, the mean of the last 24 hours), the outdoor temperature at the target hour and at the origin, the step and a calendar encoding (hour of day and weekday) of the target hour",
        "dlinear": "the 168 hours of consumption of the group before the origin; no temperature and no calendar",
        MLP_SIMPLE: "the 168 hours of consumption of the group before the origin and the outdoor temperature over the 24 hours of the horizon; no calendar encoding, no schedule indicator o_k (DLinear receives neither), no physics output and no other circuit",
    },
}


def blackbox_inputs(arms, mode):
    """{arm: inputs} of the black-box arms among `arms` in `mode`; an arm that is not a black box is refused."""
    if mode not in BLACKBOX_INPUTS:
        raise ValueError(f"mode must be one of {tuple(BLACKBOX_INPUTS)}")
    unknown = [a for a in arms if a not in BLACKBOX_INPUTS[mode]]
    if unknown:
        raise ValueError(f"Not a black-box arm: {unknown}")
    return {a: BLACKBOX_INPUTS[mode][a] for a in arms}


def _secondary(draws_by_arm, campaign, origins):
    from .secondary import secondary_measures

    return secondary_measures(draws_by_arm, campaign, origins)


def declared_inputs(campaign, calendar, schedule="nominal", groups=None):
    """o_k per group and the constant auxiliary consumption per group (r15): the median of the training
    block in the off hours for the scheduled groups, zero for the always-conditioned ones. With
    schedule='alternative' (v09, primary for A and C) o_k of the scheduled groups is derived from the
    training block alone; S and L are unaffected. `groups` (default the four) restricts the groups declared, e.g. to
    ('S',) for a public case (`calendar` is then not read)."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}")
    occupancy, auxiliary = {}, {}
    train = campaign.blocks["train"]
    for group in (groups or FOUR_GROUPS):
        spec = FOUR_GROUPS[group]
        if schedule == "alternative" and spec["regime"] == "scheduled":
            occupancy[group] = build_alternative_occupancy(campaign.timestamps, campaign.groups[group], group, calendar, train)
        else:
            occupancy[group] = build_occupancy(campaign.timestamps, group, calendar)
        if spec["regime"] == "scheduled":
            auxiliary[group] = auxiliary_from_off_hours(campaign.groups[group][train], occupancy[group][train])
        else:
            auxiliary[group] = auxiliary_always_conditioned()
    return {"occupancy": occupancy, "auxiliary": auxiliary}


def draw_seeds(seeds=SEEDS, repetitions=REPETITIONS):
    """Deterministic effective seeds, one per (seed, repetition)."""
    out = []
    for seed in seeds:
        for rep in range(repetitions):
            eff = int(np.random.SeedSequence([seed, rep]).generate_state(1)[0] % (2**31 - 1))
            out.append({"seed": seed, "repetition": rep, "effective_seed": eff})
    return out


def test_origins(campaign):
    return origin_indices(campaign.splits, campaign.timestamps, "test")


def measured_windows(series, origins):
    return np.stack([np.asarray(series)[o : o + HORIZON] for o in origins])


def fit_physics(campaign, inputs, effective_seed, groups=None, physics=None, **fit_kwargs):
    """Stage 1 of every group: identification on the training block with the weight chosen on validation.
    `physics` (public cases) holds mode, cop0, setpoint and valid, passed to `fit_group`; None leaves the call as it was."""
    fits = {}
    for group in (groups or FOUR_GROUPS):
        fits[group] = fit_group(
            campaign.groups[group], campaign.outdoor, inputs["occupancy"][group], campaign.blocks,
            auxiliary=inputs["auxiliary"][group], seed=effective_seed, **(physics or {}), **fit_kwargs,
        )
    return fits


def physics_predictions(campaign, inputs, fits, origins, *, origin_held=False, single_damping=False, physics=None):
    """Frozen-physics forecasts at the origins, per group, shape (origins, 24). `physics` (public cases) supplies the
    mode, cop0 and setpoint of the forecast (its `valid` belongs to the fit only)."""
    out = {}
    options = {k: v for k, v in (physics or {}).items() if k in ("mode", "cop0", "setpoint")}
    for group, fit in fits.items():
        if not fit.get("success") and "theta" not in fit:
            raise ValueError(f"The fit of group {group} failed and has no parameters")
        out[group] = forecast_origins(
            fit["theta"], fit["psi"], campaign.outdoor, inputs["occupancy"][group], origins,
            auxiliary=inputs["auxiliary"][group], origin_held=origin_held, single_damping=single_damping, **options,
        )
    return out


def baseline_predictions(campaign, name, mode, effective_seed, origins, *, dlinear_params=None, mlp_params=None, groups=None, valid=None):
    """`valid` (public cases; True = usable hour, None = today) makes persistence, LightGBM, DLinear and the simple MLP
    train without the samples whose target is masked and read masked lags from the value 24 h earlier or by
    interpolation (S28). The reference arms are not defined on masked data."""
    out = {}
    masked = {} if valid is None else {"valid": valid}
    if valid is not None and name in REFERENCE_ARMS:
        raise ValueError(f"The reference arm {name!r} is not defined on masked data")
    for group in (groups or FOUR_GROUPS):
        series = campaign.groups[group]
        if name == "persistence":
            out[group] = persistence(series, origins, mode, **masked)
        elif name == "lightgbm":
            out[group] = fit_predict_lightgbm(series, campaign.outdoor, campaign.timestamps, campaign.blocks, origins, mode, effective_seed, **masked)
        elif name == "dlinear":
            out[group] = fit_predict_dlinear(series, campaign.blocks, origins, mode, effective_seed, params=dlinear_params, **masked)
        elif name == MLP_SIMPLE:
            out[group] = fit_predict_mlp_simple(series, campaign.outdoor, campaign.blocks, origins, mode, effective_seed, **masked, **(mlp_params or {}))
        elif name == "profile_cubic":
            model = fit_profile(series, campaign.outdoor, campaign.timestamps, campaign.blocks["train"], cubic=True)
            out[group] = profile_predictions(model, campaign.outdoor, campaign.timestamps, origins)
        elif name == "seasonal_naive_168":
            out[group] = seasonal_naive_predictions(series, origins)
        else:
            raise ValueError(f"Unknown baseline {name!r}")
    return out


def present_regimes(groups=None):
    """The regimes of REGIMES that have at least one of `groups` (default the four: all of them), with their members
    restricted to those groups; a one-group case 'S' has only the always-conditioned regime."""
    groups = tuple(groups or FOUR_GROUPS)
    out = {}
    for regime, members in REGIMES.items():
        kept = tuple(g for g in members if g in groups)
        if kept:
            out[regime] = kept
    return out


def score(draws_by_arm, campaign, origins, groups=None):
    """NRMSE per arm, per group, per regime and pooled. `draws_by_arm[arm][group]` has shape
    (draws, origins, 24); the score of an arm is the mean over its draws of the NRMSE of each draw. `groups`
    (default the four) restricts the groups and, through `present_regimes`, the regimes."""
    groups = tuple(groups or FOUR_GROUPS)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in groups}
    table = {}
    for arm, per_group in draws_by_arm.items():
        row = {"group": {}, "regime": {}}
        for g in groups:
            row["group"][g] = float(np.mean([nrmse(d, meas[g]) for d in per_group[g]]))
        for regime, members in present_regimes(groups).items():
            n = len(per_group[members[0]])
            row["regime"][regime] = float(np.mean([
                pooled_nrmse({g: per_group[g][i] for g in members}, {g: meas[g] for g in members}) for i in range(n)
            ]))
        n = len(per_group[groups[0]])
        row["pooled"] = float(np.mean([
            pooled_nrmse({g: per_group[g][i] for g in groups}, meas) for i in range(n)
        ]))
        table[arm] = row
    return table


def score_by_mode(draws_by_arm, campaign, origins, labels, groups=None):
    """Pooled NRMSE per arm for each mode label (NZERTF: heating, cooling and 'other' = transition months), over the
    origins whose first target hour carries that label. `labels` is the per-hour label array of the series."""
    groups = tuple(groups or FOUR_GROUPS)
    origins = np.asarray(origins)
    tag = np.asarray(labels)[origins]
    meas = {g: measured_windows(campaign.groups[g], origins) for g in groups}
    out = {}
    for label in sorted(set(tag.tolist())):
        idx = np.flatnonzero(tag == label)
        scores = {}
        for arm, per_group in draws_by_arm.items():
            n = len(per_group[groups[0]])
            scores[arm] = float(np.mean([
                pooled_nrmse({g: per_group[g][i][idx] for g in groups}, {g: meas[g][idx] for g in groups}) for i in range(n)
            ]))
        out[str(label)] = {"origins": int(idx.size), "scores": scores}
    return out


def regime_significance(draws_by_arm, campaign, origins, left, rights, *, repetitions=2000, seed=0, groups=None, family="joint"):
    """H1 of v09, per regime: the per-origin loss differential is the sum over the regime's groups of the
    squared-error differential in kWh^2 (the numerator of the energy-pooled NRMSE), paired over draws
    within each origin. Holm over every regime-by-comparator test (`family` 'joint', the default), or within each regime
    over its comparators (`family` 'regime': v17, "five contrasts per regime in (Exp. E1)", the campus runner). With
    `groups` only the regimes that have one of them are tested, over those members."""
    if family not in HOLM_FAMILIES:
        raise ValueError(f"family must be one of {HOLM_FAMILIES}")
    groups = tuple(groups or FOUR_GROUPS)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in groups}
    rows = []
    for regime, members in present_regimes(groups).items():
        for right in rights:
            d = sum(paired_draw_differential(draws_by_arm[left][g], draws_by_arm[right][g], meas[g]) for g in members)
            statistic, p = dm_hln(d, 1)
            interval = moving_block_interval(d, block=min(7, len(d)), repetitions=repetitions, alpha=0.05, seed=seed)
            rows.append({"regime": regime, "left": left, "right": right, "mean_differential": float(d.mean()),
                         "statistic": statistic, "p_value": p, "interval": interval, "origins": len(d)})
    members = [None] if family == "joint" else list(present_regimes(groups))
    for regime in members:
        usable = [i for i, r in enumerate(rows) if r["p_value"] is not None and regime in (None, r["regime"])]
        for i, a in zip(usable, holm([rows[i]["p_value"] for i in usable]) if usable else []):
            rows[i]["adjusted_p"] = a
    return rows


def h1_verdicts(rows, gate=None, regimes=None):
    """Verdict of E1.a / E2.a per regime. A comparator is won when the adjusted p-value is below 0.05, the
    statistic favours the left arm and the interval of the mean differential lies entirely below zero; it
    is lost when the interval lies entirely above zero or the test runs without the criterion being met;
    it is undecided when the test is undefined or the interval spans zero. The regime is supported when
    every comparator is won, not supported when any is lost, inconclusive otherwise. `gate` is the E0
    flag per group (True, False or None): a failed gate in S or L makes the single-mode regime 'not
    evaluable', an undecided one makes it 'inconclusive'; the regime of A and C carries no gate."""
    out = {}
    for regime in (regimes or REGIMES):
        states = []
        for r in (r for r in rows if r["regime"] == regime):
            lo, hi = r["interval"]
            if r["p_value"] is None or r.get("adjusted_p") is None or lo < 0 <= hi:
                states.append("undecided")
            elif r["adjusted_p"] < H1_ALPHA and r["statistic"] < 0 and hi < 0:
                states.append("won")
            else:
                states.append("lost")
        out[regime] = "supported" if states and all(s == "won" for s in states) else (
            "not supported" if "lost" in states else "inconclusive")
    if gate is not None and "always_conditioned" in out:
        flags = [gate.get(g) for g in REGIMES["always_conditioned"]]
        if any(f is False for f in flags):
            out["always_conditioned"] = "not evaluable"
        elif any(f is None for f in flags):
            out["always_conditioned"] = "inconclusive"
    return out


def combine_h1(h1_one_step, h1_day_ahead):
    """H1 across the two horizons (E1 one step, E2 day ahead), per regime: supported when both horizons are,
    partially supported when exactly one is, not supported when neither is and one is not supported,
    inconclusive otherwise; 'not evaluable' (a failed gate) in either horizon carries over."""
    out = {}
    for regime in h1_one_step:
        pair = [h1_one_step[regime], h1_day_ahead.get(regime)]
        supported = sum(v == "supported" for v in pair)
        if "not evaluable" in pair:
            out[regime] = "not evaluable"
        elif supported == 2:
            out[regime] = "supported"
        elif supported == 1:
            out[regime] = "partially supported"
        elif "not supported" in pair:
            out[regime] = "not supported"
        else:
            out[regime] = "inconclusive"
    return out


def significance(draws_by_arm, campaign, origins, left, rights, *, repetitions=2000, seed=0, groups=None):
    """Left arm against each of the right arms, per group, with Holm over the whole family."""
    groups = tuple(groups or FOUR_GROUPS)
    meas = {g: measured_windows(campaign.groups[g], origins) for g in groups}
    rows = []
    for group in groups:
        for right in rights:
            res = compare_draws(draws_by_arm[left][group], draws_by_arm[right][group], meas[group], repetitions=repetitions, seed=seed)
            rows.append({"group": group, "left": left, "right": right, **res})
    usable = [i for i, r in enumerate(rows) if r["p_value"] is not None]
    adjusted = holm([rows[i]["p_value"] for i in usable]) if usable else []
    for i, a in zip(usable, adjusted):
        rows[i]["adjusted_p"] = a
    return rows


def _forecast_draw(ctx, draw):
    """One draw of E1/E2: the physics fits and forecasts, the nominal-schedule physics for A and C, and every
    compared arm. A module-level function so a spawned worker can run it."""
    campaign, origins, fit_kwargs = ctx["campaign"], ctx["origins"], ctx["fit_kwargs"]
    groups = ctx.get("groups") or tuple(FOUR_GROUPS)  # the public cases put their own, the campus path has neither key
    physics = ctx.get("physics")
    fits = fit_physics(campaign, ctx["inputs"], draw["effective_seed"], groups=groups, physics=physics, **(fit_kwargs or {}))
    predictions = physics_predictions(campaign, ctx["inputs"], fits, origins, origin_held=ctx["origin_held"], physics=physics)
    out = {"physics": predictions, "selected_mu": {g: fits[g]["selected_mu"] for g in groups},
           "terms": {g: fits[g]["terms"] for g in groups}, "nominal": None, "baselines": {}}
    if ctx.get("origin_held_sensitivity"):  # the same fits, the origin-hour temperature held over the horizon
        out[ORIGIN_HELD_ARM] = physics_predictions(campaign, ctx["inputs"], fits, origins, origin_held=True, physics=physics)
    if ctx["nominal_inputs"] is not None:
        nominal_fits = fit_physics(campaign, ctx["nominal_inputs"], draw["effective_seed"], groups=ctx["scheduled"], physics=physics, **(fit_kwargs or {}))
        nominal = physics_predictions(campaign, ctx["nominal_inputs"], nominal_fits, origins, origin_held=ctx["origin_held"], physics=physics)
        out["nominal"] = {g: nominal.get(g, predictions[g]) for g in groups}
    extra = {"mlp_params": ctx["mlp_params"]} if "mlp_params" in ctx else {}
    if physics is not None:
        extra.update(groups=groups, valid=physics["valid"])
    for name in ctx["compared"]:
        out["baselines"][name] = baseline_predictions(campaign, name, ctx["mode"], draw["effective_seed"], origins, dlinear_params=ctx["dlinear_params"], **extra)
    return out


def run_forecast_experiment(campaign, calendar, mode, *, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, baselines=BASELINES, reference_arms=REFERENCE_ARMS, dlinear_params=None, origin_held=False, bootstrap_repetitions=2000, schedule="alternative", gate=None, workers=1, mlp_params=None, groups=None, public=None,
                            holm_family="joint", origin_held_sensitivity=False):
    """E1 (mode 'one_step') and E2 (mode 'day_ahead'): the frozen physics against the baselines and the two
    internal reference arms on the 48 test origins. The physics forecast uses only the exogenous inputs, so
    one-step and day-ahead windows coincide for it; the baselines see the past consumption. With
    schedule='alternative' the physics arm of groups A and C runs on the training-only schedule and the
    arm 'physics_nominal' (the calendar schedule, reported as the baseline schedule) is added; for S and L
    the two coincide. `gate` is the E0 flag per group and conditions the H1 reading of S and L.

    `groups` (default the four) restricts every loop to those groups. `public` (default None: the campus path, whose
    record is unchanged) is the `extras` of `public_campaign.to_campaign`: the case runs as the one group 'S', the
    mode, setpoint and cop0 go to the fit and the forecast, the mask to the fit and the baselines, the origins are the
    valid daily origins of the test block, the reference arms are left out, and the record gains `public` (origin
    counts, usable hours and origin records per block), `descriptive_only` (fewer than 20 test origins: the tests
    are descriptive, S20(a), and the `h1` verdict of every regime reads 'descriptive', S36 B3) and, for NZERTF, `by_mode` (the score per mode label).

    Level C of protocol v17 (odd/tasks/campus-v17.md; passed by the campus runner only, the defaults leave every other
    record as it was): `holm_family='regime'` adjusts the H1 rows within each regime (see `regime_significance`), and
    `origin_held_sensitivity=True` adds the arm `physics_origin_held`, the same fits forecast with the outdoor
    temperature of the origin hour held over the horizon (the sensitivity run of E2); it is scored and enters no test."""
    if holm_family not in HOLM_FAMILIES:
        raise ValueError(f"holm_family must be one of {HOLM_FAMILIES}")
    if origin_held and origin_held_sensitivity:
        raise ValueError("The origin-held sensitivity arm needs the observed-temperature physics arm (origin_held=False)")
    if public is not None:
        groups = tuple(groups or public["groups"])
        origins = np.asarray(public["origins"]["test"], dtype=int)
        if len(origins) < 3:
            raise ValueError(f"The test block has {len(origins)} valid origins; the significance tests need at least 3")
        if reference_arms is REFERENCE_ARMS:
            reference_arms = ()
        elif reference_arms:
            raise ValueError("The reference arms are not defined on masked data")
        physics = {**public["physics"], "setpoint": public["setpoint"], "valid": public["valid"]}
    else:
        groups = tuple(groups or FOUR_GROUPS)
        origins = test_origins(campaign)
        physics = None
    scheduled = [g for g in groups if FOUR_GROUPS[g]["regime"] == "scheduled"]
    inputs = declared_inputs(campaign, calendar, schedule, groups)
    nominal_inputs = declared_inputs(campaign, calendar, "nominal", groups) if schedule == "alternative" and scheduled else None
    draws = draw_seeds(seeds, repetitions)
    compared = [*baselines, *reference_arms]
    arms = {"physics": {g: [] for g in groups}}
    if nominal_inputs is not None:
        arms["physics_nominal"] = {g: [] for g in groups}
    if origin_held_sensitivity:
        arms[ORIGIN_HELD_ARM] = {g: [] for g in groups}
    for name in compared:
        arms[name] = {g: [] for g in groups}
    selected_mu = {g: [] for g in groups}
    term_values = {g: [] for g in groups}
    ctx = {"campaign": campaign, "inputs": inputs, "nominal_inputs": nominal_inputs, "origins": origins, "fit_kwargs": fit_kwargs,
           "compared": compared, "mode": mode, "dlinear_params": dlinear_params, "origin_held": origin_held, "scheduled": scheduled}
    if mlp_params is not None:  # only when given, so the context (and its checkpoint digest) of the other runs is unchanged
        ctx["mlp_params"] = dict(mlp_params)
    if physics is not None:  # likewise: the campus context carries neither key
        ctx["groups"] = groups
        ctx["physics"] = physics
    if origin_held_sensitivity:  # likewise: only the campus E2 carries it
        ctx["origin_held_sensitivity"] = True
    for out in map_draws(_forecast_draw, ctx, draws, workers):
        for g in groups:
            arms["physics"][g].append(out["physics"][g])
            if origin_held_sensitivity:
                arms[ORIGIN_HELD_ARM][g].append(out[ORIGIN_HELD_ARM][g])
            selected_mu[g].append(out["selected_mu"][g])
            term_values[g].append(out["terms"][g])
            if nominal_inputs is not None:
                arms["physics_nominal"][g].append(out["nominal"][g])
        for name in compared:
            for g in groups:
                arms[name][g].append(out["baselines"][name][g])
    draws_by_arm = {arm: {g: np.asarray(v) for g, v in per_group.items()} for arm, per_group in arms.items()}
    regime_rows = regime_significance(draws_by_arm, campaign, origins, "physics", compared, repetitions=bootstrap_repetitions, groups=groups, family=holm_family)
    record_extra = {}
    if holm_family != "joint":
        record_extra["holm_family"] = holm_family
    if origin_held_sensitivity:
        record_extra["origin_held_sensitivity"] = {
            "arm": ORIGIN_HELD_ARM, "tested": False,
            "note": "the physics arm forecast with the outdoor temperature of the origin hour held over the horizon, on the same fits; a sensitivity run, scored and in no test"}
    if MLP_SIMPLE in compared:  # trainable parameters of the arm beside the physics arm's identified ones (no criterion)
        outputs = 1 if mode == "one_step" else HORIZON
        inputs_n = 168 + (1 if mode == "one_step" else HORIZON)
        record_extra["parameter_counts"] = {MLP_SIMPLE: {g: trainable_parameter_count(inputs_n, outputs) for g in groups},
                                            "physics_identified": len(PARAMETER_ORDER)}
    record = {
        **record_extra,
        "mode": mode,
        "origin_held": origin_held,
        "schedule": schedule,
        "draws": draws,
        "auxiliary": inputs["auxiliary"],
        "selected_mu": selected_mu,
        "term_values": term_values,
        "scores": score(draws_by_arm, campaign, origins, groups),
        "significance": significance(draws_by_arm, campaign, origins, "physics", compared, repetitions=bootstrap_repetitions, groups=groups),
        "regime_significance": regime_rows,
        "h1": h1_verdicts(regime_rows, gate, present_regimes(groups)),
        "secondary": _secondary(draws_by_arm, campaign, origins),
        "draws_by_arm": draws_by_arm,
        "origins": origins,
    }
    if public is not None:
        record["public"] = {
            "dataset": public["dataset"], "case": public["case"], "groups": list(groups),
            "origin_counts": {b: int(len(o)) for b, o in public["origins"].items()},
            "usable_hours": dict(public["usable_hours"]),
            "origin_records": public["origin_records"],
        }
        record["descriptive_only"] = bool(len(origins) < DESCRIPTIVE_BELOW)
        if record["descriptive_only"]:  # S36 B3: the p-values and intervals stay as rows, the verdict of every regime is descriptive
            record["h1"] = {regime: "descriptive" for regime in record["h1"]}
        if public["by_mode"]:
            record["by_mode"] = score_by_mode(draws_by_arm, campaign, origins, public["mode_labels"], groups)
    return record
