"""Identification at Annex 71 (protocol v17 level P1, odd/tasks/public-level.md S20(c), S32): the effective conductance of
the physics fitted on the TRAINING block of a case against the measured heat-transfer coefficient.

`identify_annex71(case_name, datasets_root=...)` loads N2 or O5, builds the one-group case with `to_campaign` and calls
`identify_case`. The fit is the campus one: mask-aware, heating mode, COP 1, the per-hour setpoint, the campus prior and the
FULL grid of its weight mu chosen on the validation block (a truncated grid biases the identified conductance: measured in W1).

Record (one case):
- criterion: G_eff in W/K (1000 x `pi5rc.effective.effective_conductance`), its relative error against the coefficient
  (103 W/K O5, 107 W/K N2), the criterion 'within 25 per cent' on the point estimate and on the bootstrap interval, and the
  verdict: supported (point and whole interval within), not supported (point outside and the whole interval outside),
  partially supported (anything between: point and interval disagree, or the interval straddles the tolerance),
  inconclusive (the fit fails, a conductance parameter sits on its bound, the usable training hours are below the minimum, or
  fewer than half of the bootstrap refits produce parameters).
- bootstrap: refits on resamples of the training DAYS (see `resample_valid`).
- diagnostics WITHOUT threshold and without verdict: C_m (kWh/K) against the derived reference 17.8 kWh/K (+-30 per cent band
  shown as a reference), tau = C_m/K_c against C_m_ref / G_ref, C_m at its bound, the selected mu, and the expectation written
  in advance (the prior is centred on 4.5 h, the reference is about 170 h, disagreement is expected).
- sensitivity: G_eff over the usable `sub_windows(train, valid)` windows (E8 pattern), a range, reported beside the interval.

Bootstrap design (declared limit): the physics is a state-space model, so the resample must keep the time order. The training
block is cut into consecutive blocks of `block_days` days; as many blocks as there are are drawn with replacement; the days
of the blocks never drawn are masked (valid False, the physics still runs through them with the interpolated placeholder
`fit_group` uses) and the original order and the original mask are kept. A block drawn twice counts once, because `fit_group`
takes 0/1 weights: each resample keeps about 63 per cent of the blocks, so the interval is that of a smaller sample than the
original (wider than a full-weight bootstrap, conservative) and the duplicates of a classic bootstrap are not reproduced.
Block length 3 days and 100 repetitions by default: three days span the synoptic weather regimes that make neighbouring days
alike while leaving about 8 blocks in the 22 usable days of O5 and about 23 in N2; each repetition is one full-grid fit, so 100 repetitions
are about 100 fits spread over the workers; the wall time at full `max_nfev` is NOT yet measured (the smoke ran 7 fits at max_nfev 40).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Thermal network and energy balance", "Physics-informed loss"],
    "equations": ["6", "17", "18"],
    "invariants": ["effective_conductance_steady_load", "fit_selects_mu_on_validation"],
}

import time

import numpy as np

from pi5rc.effective import effective_conductance, time_constant
from pi5rc.fit_real import MU_GRID, PARAMETER_ORDER, fit_group
from pi5rc.forecast import make_parameters

from .windows import sub_windows

HTC_W_PER_K = {"O5": 103.0, "N2": 107.0}
CASES = tuple(sorted(HTC_W_PER_K))
TOLERANCE = 0.25
C_M_REFERENCE_KWH_PER_K = 17.8  # 64 MJ/K
C_M_BAND = 0.30
BLOCK_DAYS = 3
REPETITIONS = 100
BOOTSTRAP_SEED = 20261122
ALPHA = 0.05
MIN_USABLE_TRAIN_HOURS = 24  # the protocol's minimum (v17): one day of usable hours; below it the identification is inconclusive
CONDUCTANCES = ("h_em", "h_ms", "h_is", "h_w", "h_ve")
VERDICTS = ("supported", "partially supported", "not supported", "inconclusive")
EXPECTATION = ("the prior is centred on 4.5 h, the reference is about 170 h, disagreement is expected "
               "(S20(c): C_m and tau are diagnostics, with no threshold and no verdict)")


def resample_valid(valid, train, *, block_days, rng):
    """`valid` with the training days of the blocks never drawn masked: original order and original mask kept, never in place."""
    valid = np.asarray(valid, bool)
    size = block_days * 24
    n = train.stop - train.start
    blocks = -(-n // size)
    drawn = np.unique(rng.integers(0, blocks, size=blocks))
    keep = np.zeros(n, dtype=bool)
    for b in drawn:
        keep[b * size : (b + 1) * size] = True
    out = valid.copy()
    out[train] &= keep
    return out


def _summary(fit):
    """What every refit reports: G_eff in W/K, the parameters, the bound record. None when it produced no parameters."""
    if "theta" not in fit or not np.all(np.isfinite(fit["theta"])):
        return {"ok": False, "reason": fit.get("reason", "no parameters")}
    p = make_parameters(fit["theta"])
    return {
        "ok": True, "success": bool(fit["success"]), "g_eff_w_per_k": 1000.0 * float(effective_conductance(p)),
        "theta": list(fit["theta"]), "c_m": float(p.c_m), "tau_h": float(time_constant(p)), "at_bound": list(fit["at_bound"]),
        "selected_mu": fit["selected_mu"], "usable_hours": fit.get("usable_hours"), "seconds": fit["seconds"],
        "parameters": {n: float(v) for n, v in zip(PARAMETER_ORDER, fit["theta"] + fit["psi"])},
    }


def _fit_task(ctx, task):
    """One refit: the point fit, a sensitivity window or a bootstrap resample. Module level so a spawned worker can run it."""
    n = len(ctx["energy"])
    try:
        fit = fit_group(
            ctx["energy"], ctx["outdoor"], np.ones(n, dtype=int), {**ctx["blocks"], "train": slice(*task["train"])}, auxiliary=0.0,
            seed=ctx["fit_seed"], mu_grid=ctx["mu_grid"], cop0=ctx["cop0"], mode=ctx["mode"], setpoint=ctx["setpoint"],
            valid=task["valid"] if "valid" in task else ctx["valid"], **ctx["fit_kwargs"],
        )
    except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {"ok": False, "reason": str(exc)}
    return _summary(fit)


def _relative(g, reference):
    return abs(g - reference) / reference


def identify_case(campaign, extras, *, case_name, reference_w_per_k, tolerance=TOLERANCE, block_days=BLOCK_DAYS,
                  repetitions=REPETITIONS, seed=BOOTSTRAP_SEED, alpha=ALPHA, workers=1, mu_grid=MU_GRID,
                  min_usable_hours=MIN_USABLE_TRAIN_HOURS, fit_seed=0, fit_kwargs=None, c_m_reference=C_M_REFERENCE_KWH_PER_K):
    """The record of one case (module docstring) from a `to_campaign` pair; `reference_w_per_k` is the measured coefficient.

    `mu_grid` defaults to the full campus grid; `fit_kwargs` goes to `fit_group` (e.g. max_nfev for a smoke). Inputs are never modified."""
    from .draws_exec import map_draws

    started = time.perf_counter()
    if repetitions < 2 or block_days < 1 or not 0 < alpha < 1:
        raise ValueError("repetitions >= 2, block_days >= 1 and 0 < alpha < 1 required")
    group = extras["groups"][0]
    blocks = campaign.blocks
    train = blocks["train"]
    valid = np.asarray(extras["valid"], bool)
    usable = int(valid[train].sum())
    physics = extras["physics"]
    ctx = {"energy": np.asarray(campaign.groups[group], float), "outdoor": np.asarray(campaign.outdoor, float), "blocks": blocks,
           "valid": valid, "setpoint": np.asarray(extras["setpoint"], float), "mode": physics["mode"], "cop0": physics["cop0"],
           "mu_grid": tuple(mu_grid), "fit_seed": fit_seed, "fit_kwargs": dict(fit_kwargs or {})}
    reference_g = float(reference_w_per_k)
    tau_reference = c_m_reference / (reference_g / 1000.0)
    scope = {"extended_segment_only": case_name == "O5",
             "note": ("O5: the training block is the extended segment only (coheating masked); the criterion is reported as such"
                      if case_name == "O5" else "")}
    record = {
        "level": "P1", "case": case_name, "group": group, "mode": physics["mode"], "cop0": physics["cop0"], "scope": scope,
        "reference": {"g_eff_w_per_k": reference_g, "tolerance": tolerance, "c_m_kwh_per_k": c_m_reference,
                      "c_m_band": C_M_BAND, "tau_h": tau_reference, "source": "protocol v17, level P1 (heat-transfer coefficient, derived C_m)"},
        "usable_training_hours": usable, "min_usable_hours": min_usable_hours, "mu_grid": list(mu_grid), "workers": workers,
        "g_eff_w_per_k": None, "relative_error": None, "within_tolerance_point": None, "theta": None, "fit": None,
        "conductances_at_bound": None, "bootstrap": None, "sensitivity": None, "diagnostics": None,
    }

    def finish(verdict, reason):
        record.update(verdict=verdict, verdict_reason=reason, seconds=time.perf_counter() - started)
        return record

    if usable < min_usable_hours:
        return finish("inconclusive", f"usable training hours {usable} are below the minimum {min_usable_hours}")

    windows = {name: w for name, w in sub_windows(train, valid).items()}
    tasks = [{"kind": "point", "train": (train.start, train.stop)}]
    tasks += [{"kind": "window", "name": n, "train": (w.window.start, w.window.stop)} for n, w in windows.items() if w.usable]
    for i in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        tasks.append({"kind": "boot", "train": (train.start, train.stop),
                      "valid": resample_valid(valid, train, block_days=block_days, rng=rng)})
    results = map_draws(_fit_task, ctx, tasks, workers)
    point, rest = results[0], results[1:]
    window_results = dict(zip([t["name"] for t in tasks if t["kind"] == "window"], rest[: len(tasks) - 1 - repetitions]))
    boots = rest[len(tasks) - 1 - repetitions :]

    record["fit"] = {k: point.get(k) for k in ("ok", "success", "selected_mu", "at_bound", "usable_hours", "seconds", "reason")}
    if not point["ok"]:
        return finish("inconclusive", f"the fit failed: {point['reason']}")
    g = point["g_eff_w_per_k"]
    error = _relative(g, reference_g)
    record.update(g_eff_w_per_k=g, relative_error=error, within_tolerance_point=bool(error <= tolerance), theta=point["theta"],
                  parameters=point["parameters"], conductances_at_bound=[n for n in point["at_bound"] if n in CONDUCTANCES])
    record["diagnostics"] = {
        "c_m_kwh_per_k": point["c_m"], "c_m_reference_kwh_per_k": c_m_reference,
        "c_m_reference_band_kwh_per_k": [c_m_reference * (1 - C_M_BAND), c_m_reference * (1 + C_M_BAND)],
        "c_m_relative_difference": _relative(point["c_m"], c_m_reference),
        "tau_h": point["tau_h"], "tau_reference_h": tau_reference, "tau_relative_difference": _relative(point["tau_h"], tau_reference),
        "c_m_at_bound": "c_m" in point["at_bound"], "selected_mu": point["selected_mu"], "expectation": EXPECTATION,
    }

    good = [b for b in boots if b["ok"]]
    errors = [_relative(b["g_eff_w_per_k"], reference_g) for b in good]
    interval_g = [float(x) for x in np.quantile([b["g_eff_w_per_k"] for b in good], [alpha / 2, 1 - alpha / 2])] if good else None
    interval_e = [float(x) for x in np.quantile(errors, [alpha / 2, 1 - alpha / 2])] if good else None
    record["bootstrap"] = {
        "unit": "days", "block_days": block_days, "repetitions": repetitions, "seed": seed, "alpha": alpha,
        "resampling": ("blocks of consecutive training days drawn with replacement; days of undrawn blocks masked, original time "
                       "order and original mask kept; a block drawn twice counts once (0/1 weights, about 63 per cent of the "
                       "blocks kept, interval wider than a full-weight bootstrap)"),
        "successful": len(good), "failed": repetitions - len(good), "not_converged": sum(not b["success"] for b in good),
        "conductance_at_bound": sum(bool(set(b["at_bound"]) & set(CONDUCTANCES)) for b in good),
        "interval_g_eff_w_per_k": interval_g, "interval_relative_error": interval_e,
        "interval_within_tolerance": None if interval_e is None else bool(interval_e[1] <= tolerance),
        "interval_overlaps_tolerance": None if interval_e is None else bool(interval_e[0] <= tolerance),
        "reasons": sorted({b["reason"] for b in boots if not b["ok"]}),
    }
    table = {}
    for name, w in windows.items():
        row = {"usable_hours": w.usable_hours, "usable": bool(w.usable), "g_eff_w_per_k": None, "relative_error": None}
        r = window_results.get(name)
        if r is not None and r["ok"]:
            row.update(g_eff_w_per_k=r["g_eff_w_per_k"], relative_error=_relative(r["g_eff_w_per_k"], reference_g),
                       c_m_kwh_per_k=r["c_m"], tau_h=r["tau_h"], at_bound=r["at_bound"], success=r["success"])
        elif r is not None:
            row["reason"] = r["reason"]
        table[name] = row
    values = [r["g_eff_w_per_k"] for r in table.values() if r["g_eff_w_per_k"] is not None]
    record["sensitivity"] = {"windows": table, "range_g_eff_w_per_k": [min(values), max(values)] if values else None,
                             "note": "a range over refits on sub-windows of the training block, not a confidence interval"}

    if not point["success"]:
        return finish("inconclusive", "the fit did not converge")
    if record["conductances_at_bound"]:
        return finish("inconclusive", f"conductance parameters at a bound: {record['conductances_at_bound']}")
    if len(good) * 2 < repetitions:
        return finish("inconclusive", f"only {len(good)} of {repetitions} bootstrap refits produced parameters")
    b = record["bootstrap"]
    if record["within_tolerance_point"] and b["interval_within_tolerance"]:
        return finish("supported", "the point estimate and the whole interval are within tolerance")
    if not record["within_tolerance_point"] and not b["interval_overlaps_tolerance"]:
        return finish("not supported", "the point estimate and the whole interval are outside tolerance")
    return finish("partially supported", "the point estimate and the interval do not agree on the tolerance, or the interval straddles it")


def identify_annex71(case_name, *, datasets_root, mu_grid=MU_GRID, **options):
    """Load an Annex 71 case (N2 or O5) and identify it; `options` go to `identify_case`. NZERTF is refused."""
    if case_name in ("Y1", "Y2"):
        raise ValueError(f"NZERTF case {case_name} has no identification criterion: the COP is not identifiable from electrical "
                         "power alone and there is no heat-transfer coefficient (odd/tasks/public-level.md S20(b), S27)")
    if case_name not in HTC_W_PER_K:
        raise ValueError(f"identify_annex71 reads the Annex 71 cases {' and '.join(CASES)}, not {case_name!r}")
    from .data_public import load_public_case
    from .public_campaign import to_campaign

    campaign, extras = to_campaign(load_public_case(datasets_root, "annex71", case_name))
    return identify_case(campaign, extras, case_name=case_name, reference_w_per_k=HTC_W_PER_K[case_name], mu_grid=mu_grid, **options)


__all__ = ["HTC_W_PER_K", "identify_annex71", "identify_case", "resample_valid"]
