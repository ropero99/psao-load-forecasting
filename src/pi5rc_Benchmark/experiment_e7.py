"""Experiment E7 of protocol v09: the staged residual correction (the proposal's H5), read per group.

v09 adds arm four (the profile plus cubic temperature, the stronger data-only control, contrast H7c,
descriptive) and arm five (an unbounded data-only MLP, outside the H5 family), and reads the verdict in
each group on H7a and H7b, Holm-adjusted over the two contrasts within the group. The pooled contrasts
remain as a description.

Arms: the frozen physics alone; the hybrid (physics plus the bounded correction of Ec. 24, trained with
Ec. 25 on the training block, kept only if it lowers the validation NRMSE by more than 1 percentage point);
a same-size network with no physics beneath it (the black-box control); and the baselines of E1. H7a: the
hybrid lowers the test NRMSE of the physics alone by more than 1 percentage point. H7b: the hybrid has a
lower error than the network without physics. Both are judged by Diebold-Mariano with the HLN correction on
the 48 daily origins, Holm-adjusted over the two contrasts.

Public cases (odd/tasks/public-level.md, S31). `public=extras` of `public_campaign.to_campaign` runs the same
experiment on one case as the one always-conditioned group 'S': stage 1 is the mask-aware fit with the case's
mode, cop0 and per-hour setpoint; the frozen physics of the corrector and of every window carries them too; the
corrector (bound beta of the mean hourly energy of the USABLE training hours, same architecture, Huber threshold,
weight decay, validation gate and tolerance) and the same-size network without physics train on usable hours only;
the hour-of-day inputs read the LOCAL clock of the case; the origins are the valid daily origins of the test block,
descriptive only below 20 of them (S36: every verdict then reads 'descriptive', the p-values stay as rows, and E7.a, a nested contrast,
is tested with Giacomini-White, the Diebold-Mariano p-value kept as a descriptive entry). The unbounded MLP and the reference arms are not defined on masked data and are
left out. Without `public` (campus, toy) nothing changes.

Level C of protocol v17 (odd/tasks/campus-v17.md, S2). `e7a_test="giacomini-white"`, passed by the campus runner only,
judges E7.a by the unconditional Giacomini-White test (`stats.gw_test(d, 1, instrument="constant", window="fixed")`,
v17 lines 39, 296 and 466) with the Diebold-Mariano-HLN statistic kept as a descriptive entry, exactly as the public
branch does; the default ("diebold-mariano") leaves the toy and every other record as it was (the toy gate computes
its own Giacomini-White reading).
"""

from __future__ import annotations

import numpy as np

from pi5rc.corrector import apply_corrector, fit_group_corrector, train_corrector
from pi5rc.corrector_ref import (BETA, GATE_TOLERANCE, HUBER_FACTOR, apply_scaler, bound, bounded_correction, build_features, fit_scaler, gate,
                                 robust_sd)
from pi5rc.corrector_ref import nrmse as nrmse_percent
from pi5rc.forecast import CONTEXT, HORIZON, group_model
from pi5rc.groups import FOUR_GROUPS

from .experiment_e3 import contrast_row, contrast_values
from .draws_exec import map_draws
from .mlp_data_only import fit_mlp_data_only, predict_mlp_data_only
from .experiments import (BASELINES, DESCRIPTIVE_BELOW, REFERENCE_ARMS, REPETITIONS, SEEDS, baseline_predictions, declared_inputs, draw_seeds,
                          fit_physics, measured_windows, present_regimes, score, score_by_mode, test_origins)
from .stats import gw_test, holm, nrmse, pooled_nrmse

ALPHA = 0.05
IMPROVEMENT_PP = GATE_TOLERANCE  # the same 1 percentage point as the validation gate
PHYSICS_COLUMNS = (9, 10, 11)  # physics energy, mass temperature and load: zeroed in the black-box control
AT_BOUND_FRACTION = 0.99
DEFAULT_REFERENCE_ARMS = REFERENCE_ARMS[:1]
E7A_TESTS = ("diebold-mariano", "giacomini-white")


def _secondary(draws_by_arm, campaign, origins, clock=None):
    from types import SimpleNamespace

    from .secondary import secondary_measures

    if clock is not None:  # public cases: the by-hour reading is by LOCAL hour of day
        campaign = SimpleNamespace(timestamps=clock, groups=campaign.groups)
    return secondary_measures(draws_by_arm, campaign, origins)


def verdict(h7a, h7b, gate_discarded_everywhere):
    """Protocol v08 rule: inconclusive when the validation gate discards the correction in every group;
    supported when both hold; partially supported when only H7a holds; otherwise not supported."""
    if gate_discarded_everywhere:
        return "inconclusive"
    if h7a and h7b:
        return "supported"
    return "partially supported" if h7a else "not supported"


def _h7a_row(d, *, gw, repetitions, seed):
    """The row of E7.a over the per-origin differential `d`. Default (toy): `contrast_row` (Diebold-Mariano with the HLN
    correction), unchanged. Public cases (S36 B2) and the campus (`e7a_test="giacomini-white"`, campus-v17 S2), `gw` True:
    the nested contrast (the hybrid contains the physics) is tested with Giacomini-White (`stats.gw_test`, the unconditional
    version) on the same differential; the row keeps `mean_differential` and `interval` of `contrast_row`, takes the
    statistic and the p-value of the GW test (None when it is undefined) and holds the Diebold-Mariano statistic and
    p-value as a descriptive entry only."""
    row = contrast_row(d, repetitions=repetitions, seed=seed)
    if not gw:
        return row
    try:
        gw = gw_test(d, 1, instrument="constant", window="fixed")
    except ValueError:  # too few origins or a non-finite value: the test is undefined, never confirmed
        gw = {"statistic": None, "p_value": None, "df": None}
    return {**row, "test": "giacomini-white", "statistic": gw["statistic"], "p_value": gw["p_value"], "df": gw["df"],
            "dm_descriptive": {"statistic": row["statistic"], "p_value": row["p_value"]}}


def blackbox_features(features):
    """The same twelve inputs with the three physics columns set to zero (same network size, no physics)."""
    x = np.array(features, dtype=float, copy=True)
    x[:, list(PHYSICS_COLUMNS)] = 0.0
    return x


def _physics_options(physics, window=slice(None)):
    """The mode, cop0 and setpoint (sliced to `window`) for group_model; nothing when `physics` is None (campus path)."""
    options = {}
    for key in ("mode", "cop0"):
        if physics and physics.get(key) is not None:
            options[key] = physics[key]
    if physics and physics.get("setpoint") is not None:
        sp = physics["setpoint"]
        options["setpoint"] = sp if np.ndim(sp) == 0 else np.asarray(sp, dtype=float)[window]
    return options


def train_physics(theta, psi, campaign, occupancy, auxiliary, end, *, physics=None):
    """Frozen physics over [0, end), the hours the corrector trains on. `physics` (public cases) holds mode, cop0 and
    setpoint (a per-hour array over the whole series)."""
    return group_model(theta, psi, campaign.outdoor[:end], occupancy[:end], auxiliary=auxiliary, **_physics_options(physics, slice(0, end)))


def window_features(theta, psi, campaign, occupancy, auxiliary, origin, *, physics=None, clock=None):
    """Physics and features of the 24 forecast hours of one origin, run over the 168-hour context first. `clock` (public
    cases) is the local wall-clock axis the hour-of-day inputs read; default the axis of the campaign."""
    start, end = origin - CONTEXT, origin + HORIZON
    run = group_model(theta, psi, campaign.outdoor[start:end], occupancy[start:end], auxiliary=auxiliary, **_physics_options(physics, slice(start, end)))
    stamps = campaign.timestamps if clock is None else clock
    x = build_features(stamps[start:end], campaign.outdoor[start:end], occupancy[start:end], run)
    return x[CONTEXT:], run["energy"][CONTEXT:]


def fit_corrector_usable(physics_energy, measured, features, blocks, valid, *, seed, beta=BETA, tolerance=GATE_TOLERANCE, **train_kwargs):
    """`pi5rc.corrector.fit_group_corrector` on the usable hours only (`valid`, True = usable, over the same series): the
    bound is beta times the mean of the usable training hours, the Huber threshold and the scaler read the usable
    training residual and features, the early stopping and the gate read the usable validation hours. A masked hour
    is never read, whatever its value. With every hour usable the result is that of `fit_group_corrector`."""
    train, val = blocks["train"], blocks["validation"]
    ok = np.asarray(valid, dtype=bool)
    tr = np.arange(len(ok))[train]
    tr = tr[ok[tr]]
    va = np.arange(len(ok))[val]
    va = va[ok[va]]
    physics, measured = np.asarray(physics_energy, float), np.asarray(measured, float)
    residual = measured - physics
    s = bound(measured[tr].mean(), beta)
    sd = robust_sd(residual[tr])
    delta = HUBER_FACTOR * (sd if sd > 0 else max(float(np.std(residual[tr])), 1e-6))
    scaler = fit_scaler(features[tr])
    x = apply_scaler(features, scaler)
    weights, history = train_corrector(x[tr], residual[tr], x[va], residual[va], s=s, delta=delta, seed=seed, **train_kwargs)
    hybrid_val = physics[va] + bounded_correction(weights, x[va], s)
    nrmse_physics, nrmse_hybrid = nrmse_percent(physics[va], measured[va]), nrmse_percent(hybrid_val, measured[va])
    return {"kept": gate(nrmse_physics, nrmse_hybrid, tolerance), "weights": weights, "scaler": scaler, "s": s, "delta": delta,
            "nrmse_physics_validation": nrmse_physics, "nrmse_hybrid_validation": nrmse_hybrid, "tolerance": tolerance,
            "history": history, "seed": seed}


def _e7_draw(ctx, draw):
    """One draw of E7: the frozen physics, the gated hybrid, the black box, the unbounded MLP, and the
    external arms, per group. Module level so a spawned worker can run it."""
    campaign, inputs, origins, end = ctx["campaign"], ctx["inputs"], ctx["origins"], ctx["end"]
    corrector_kwargs = ctx["corrector_kwargs"]
    seed = draw["effective_seed"]
    groups = ctx.get("groups") or tuple(FOUR_GROUPS)  # the public cases put their own keys; the campus context has none of them
    physics, clock = ctx.get("physics"), ctx.get("clock")
    fits = fit_physics(campaign, inputs, seed, **({"groups": groups, "physics": physics} if physics is not None else {}), **ctx["fit_kwargs"])
    arm_names = ("physics", "hybrid", "blackbox") if physics is not None else ("physics", "hybrid", "blackbox", "mlp_data_only")
    out = {"gate": {}, "at_bound": {}, "arms": {a: {} for a in arm_names}, "external": {}}
    stamps = campaign.timestamps if clock is None else clock
    for g in groups:
        occ, aux, fit = inputs["occupancy"][g], inputs["auxiliary"][g], fits[g]
        measured = np.asarray(campaign.groups[g], float)
        run = train_physics(fit["theta"], fit["psi"], campaign, occ, aux, end, physics=physics)
        x = build_features(stamps[:end], campaign.outdoor[:end], occ[:end], run)
        if physics is None:
            hybrid = fit_group_corrector(run["energy"], measured[:end], x, campaign.blocks, seed=seed, **corrector_kwargs)
            base = np.full(end, measured[campaign.blocks["train"]].mean())
            control = fit_group_corrector(base, measured[:end], blackbox_features(x), campaign.blocks, seed=seed, **corrector_kwargs)
            mlp = fit_mlp_data_only(measured[:end], blackbox_features(x), campaign.blocks, seed=seed, **corrector_kwargs)
        else:  # usable hours only: the masked ones are NaN in the load and never read
            ok = np.asarray(physics["valid"], dtype=bool)[:end]
            train = np.arange(end)[campaign.blocks["train"]]
            hybrid = fit_corrector_usable(run["energy"], measured[:end], x, campaign.blocks, ok, seed=seed, **corrector_kwargs)
            base = np.full(end, measured[train[ok[train]]].mean())
            control = fit_corrector_usable(base, measured[:end], blackbox_features(x), campaign.blocks, ok, seed=seed, **corrector_kwargs)
        control["kept"] = True  # the control is an arm, never gated
        out["gate"][g] = bool(hybrid["kept"])
        phys_w, hyb_w, box_w, mlp_w, hit = [], [], [], [], []
        for o in origins:
            xw, ew = window_features(fit["theta"], fit["psi"], campaign, occ, aux, o, physics=physics, clock=clock)
            phys_w.append(ew)
            hyb_w.append(apply_corrector(hybrid, xw, ew))
            box_w.append(apply_corrector(control, blackbox_features(xw), np.full(HORIZON, base[0])))
            if physics is None:
                mlp_w.append(predict_mlp_data_only(mlp, blackbox_features(xw)))
            hit.append(np.abs(hyb_w[-1] - ew) >= AT_BOUND_FRACTION * hybrid["s"])
        out["arms"]["physics"][g], out["arms"]["hybrid"][g] = np.array(phys_w), np.array(hyb_w)
        out["arms"]["blackbox"][g] = np.array(box_w)
        if physics is None:
            out["arms"]["mlp_data_only"][g] = np.array(mlp_w)
        out["at_bound"][g] = float(np.mean(hit)) if hybrid["kept"] else 0.0
    extra = {"groups": groups, "valid": physics["valid"]} if physics is not None else {}
    for name in (*ctx["baselines"], *ctx["reference_arms"]):
        out["external"][name] = baseline_predictions(campaign, name, ctx["baseline_mode"], seed, origins, **extra)
    if "comparison" in ctx:  # the toy comparison table's arms (comparison_arms); absent from the context of every other run
        from . import comparison_arms

        out["comparison"] = comparison_arms.draw(ctx, fits, seed)
    return out


def run_e7(campaign, calendar, *, schedule="alternative", workers=1, seeds=SEEDS, repetitions=REPETITIONS, fit_kwargs=None, corrector_kwargs=None,
           baselines=BASELINES, reference_arms=DEFAULT_REFERENCE_ARMS, baseline_mode="day_ahead", bootstrap_repetitions=2000, comparison=None,
           groups=None, public=None, physics=None, e7a_test="diebold-mariano"):
    """`comparison` is None for every run but the toy comparison table: a dict {"truth": truth["parameters"], "aggregate_a_cap": 0.97}
    adds the `comparison` block of `comparison_arms` (aggregate physics and hybrid, true-parameter arm, tau readings) to the
    record, on the same draws, origins and fits; nothing else in the record changes.

    `public` (default None: the campus and toy path, whose record is unchanged) is the `extras` of
    `public_campaign.to_campaign`: see the module docstring. `groups` (default the four, or the case's own) restricts every
    loop; `physics` overrides or completes the options of the physics (mode, cop0, setpoint, valid) that `public` supplies.

    `e7a_test` ("diebold-mariano", the default, or "giacomini-white", passed by the campus runner): the test of E7.a; the
    public cases always use Giacomini-White. With "giacomini-white" the record names it under `e7a_test`."""
    if e7a_test not in E7A_TESTS:
        raise ValueError(f"e7a_test must be one of {E7A_TESTS}")
    if comparison is not None:
        from . import comparison_arms

        if public is not None:
            raise ValueError("The comparison table is not defined on a public case")
        comparison = comparison_arms.validate(comparison)
    fit_kwargs, corrector_kwargs = dict(fit_kwargs or {}), dict(corrector_kwargs or {})
    clock = None
    if public is not None:
        groups = tuple(groups or public["groups"])
        origins = np.asarray(public["origins"]["test"], dtype=int)
        if len(origins) < 3:
            raise ValueError(f"The test block has {len(origins)} valid origins; the significance tests need at least 3")
        if reference_arms is DEFAULT_REFERENCE_ARMS:
            reference_arms = ()
        elif reference_arms:
            raise ValueError("The reference arms are not defined on masked data")
        physics = {**public["physics"], "setpoint": public["setpoint"], "valid": public["valid"], **(physics or {})}
        clock = public["local_timestamps"]
    else:
        groups = tuple(groups or FOUR_GROUPS)
        origins = test_origins(campaign)
    inputs = declared_inputs(campaign, calendar, schedule, groups)
    draws = draw_seeds(seeds, repetitions)
    end = campaign.blocks["validation"].stop
    arm_names = ("physics", "hybrid", "blackbox") if public is not None else ("physics", "hybrid", "blackbox", "mlp_data_only")
    arms = {name: {g: [] for g in groups} for name in (*arm_names, *baselines, *reference_arms)}
    gate, at_bound = {g: [] for g in groups}, {g: [] for g in groups}
    ctx = {"campaign": campaign, "inputs": inputs, "origins": origins, "end": end, "fit_kwargs": fit_kwargs,
           "corrector_kwargs": corrector_kwargs, "baselines": baselines, "reference_arms": reference_arms, "baseline_mode": baseline_mode}
    if comparison is not None:  # only when given, so the context (and its checkpoint digest) of the other runs is unchanged
        ctx["comparison"] = comparison
    if public is not None:  # likewise: the campus context carries none of these keys
        ctx.update(groups=groups, physics=physics, clock=clock)
    outputs = []
    for out in map_draws(_e7_draw, ctx, draws, workers):
        outputs.append(out.get("comparison"))
        for g in groups:
            gate[g].append(out["gate"][g])
            at_bound[g].append(out["at_bound"][g])
            for arm in arm_names:
                arms[arm][g].append(out["arms"][arm][g])
        for name in (*baselines, *reference_arms):
            for g in groups:
                arms[name][g].append(out["external"][name][g])
    draws_by_arm = {a: {g: np.asarray(v) for g, v in per.items()} for a, per in arms.items()}
    meas = {g: measured_windows(campaign.groups[g], origins) for g in groups}
    n = len(draws)

    def pooled(arm, groups):
        return float(np.mean([pooled_nrmse({g: draws_by_arm[arm][g][i] for g in groups}, {g: meas[g] for g in groups}) for i in range(n)]))

    def summed(left, right):
        return sum(contrast_values(draws_by_arm[left][g], draws_by_arm[right][g], meas[g]) for g in groups)

    is_public = public is not None
    use_gw = is_public or e7a_test == "giacomini-white"
    descriptive = is_public and len(origins) < DESCRIPTIVE_BELOW  # S36 B3: every verdict of the case reads 'descriptive'
    rows = {"H7a": _h7a_row(summed("hybrid", "physics"), gw=use_gw, repetitions=bootstrap_repetitions, seed=7),
            "H7b": contrast_row(summed("hybrid", "blackbox"), repetitions=bootstrap_repetitions, seed=8)}
    usable = [k for k, r in rows.items() if r["p_value"] is not None]
    for k, a in zip(usable, holm([rows[k]["p_value"] for k in usable])):
        rows[k]["adjusted_p"] = a
    gain_pp = pooled("physics", groups) - pooled("hybrid", groups)
    holds = lambda r: r.get("adjusted_p") is not None and r["adjusted_p"] < ALPHA and r["interval"][1] < 0
    h7a = bool(holds(rows["H7a"]) and gain_pp > IMPROVEMENT_PP)
    h7b = bool(holds(rows["H7b"]))
    discarded = not any(any(v) for v in gate.values())
    by_group, verdicts = {}, {}
    for g in groups:
        rows_g = {"H7a": _h7a_row(contrast_values(draws_by_arm["hybrid"][g], draws_by_arm["physics"][g], meas[g]), gw=use_gw, repetitions=bootstrap_repetitions, seed=7),
                  "H7b": contrast_row(contrast_values(draws_by_arm["hybrid"][g], draws_by_arm["blackbox"][g], meas[g]), repetitions=bootstrap_repetitions, seed=8)}
        usable_g = [k for k, r in rows_g.items() if r["p_value"] is not None]
        for k, a in zip(usable_g, holm([rows_g[k]["p_value"] for k in usable_g]) if usable_g else []):
            rows_g[k]["adjusted_p"] = a
        gain_g = float(np.mean([nrmse(d, meas[g]) for d in draws_by_arm["physics"][g]]) - np.mean([nrmse(d, meas[g]) for d in draws_by_arm["hybrid"][g]]))
        ha, hb = bool(holds(rows_g["H7a"]) and gain_g > IMPROVEMENT_PP), bool(holds(rows_g["H7b"]))
        verdicts[g] = "descriptive" if descriptive else verdict(ha, hb, not any(gate[g]))
        # H7c is descriptive: hybrid against the stronger data-only control, no family, no verdict.
        by_group[g] = {**rows_g, "gain_pp": gain_g}
        if "profile_cubic" in draws_by_arm:  # not defined on masked data, so absent from the public cases
            by_group[g]["H7c"] = contrast_row(contrast_values(draws_by_arm["hybrid"][g], draws_by_arm["profile_cubic"][g], meas[g]), repetitions=bootstrap_repetitions, seed=9)
    per_group = {g: {"nrmse": {a: float(np.mean([nrmse(d, meas[g]) for d in draws_by_arm[a][g]])) for a in draws_by_arm},
                     "gate_kept_fraction": float(np.mean(gate[g])), "hours_at_bound_fraction": float(np.mean(at_bound[g]))}
                 for g in groups}
    record = {
        "draws": draws, "origins": origins, "scores": score(draws_by_arm, campaign, origins, groups), "per_group": per_group,
        "contrasts": rows, "gain_pp": gain_pp, "improvement_threshold_pp": IMPROVEMENT_PP,
        "H7a": None if descriptive else h7a, "H7b": None if descriptive else h7b, "gate_discarded_everywhere": discarded,
        "verdict": verdicts, "contrasts_by_group": by_group,
        "verdict_pooled_v08": "descriptive" if descriptive else verdict(h7a, h7b, discarded),
        "regimes": {name: {a: pooled(a, members) for a in draws_by_arm} for name, members in present_regimes(groups).items()},
        "secondary": _secondary(draws_by_arm, campaign, origins, clock),
        "draws_by_arm": draws_by_arm,
    }
    if e7a_test != "diebold-mariano":
        record["e7a_test"] = e7a_test
    if public is not None:
        record["public"] = {
            "dataset": public["dataset"], "case": public["case"], "groups": list(groups),
            "origin_counts": {b: int(len(o)) for b, o in public["origins"].items()},
            "usable_hours": dict(public["usable_hours"]),
            "origin_records": public["origin_records"],
            "arms_not_run": ["mlp_data_only", "profile_cubic", "seasonal_naive_168"],
        }
        record["descriptive_only"] = bool(descriptive)
        if public["by_mode"]:
            record["by_mode"] = score_by_mode(draws_by_arm, campaign, origins, public["mode_labels"], groups)
    if comparison is not None:
        from . import comparison_arms

        record["comparison"] = comparison_arms.summarize(campaign, inputs, origins, draws_by_arm, outputs, comparison, bootstrap_repetitions=bootstrap_repetitions)
    return record
