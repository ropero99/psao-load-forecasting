"""Gate runner of the toy level of protocol v11 ("Levels and acceptance criteria declared before any run").

Reads the per-experiment records of the toy worlds and applies the v11 thresholds, hypothesis by hypothesis,
each with its interval and never as a bare cut:

- T0 is split in two confirmation worlds (toy gate S11). T0a (the clean world) must CONFIRM H3a (E8.c, tau relative error <= 15 % in S and L; A and C are a diagnostic without threshold), H1 (E3.a, structural solve beats the
  free head by >= 1 pp NRMSE, DM + HLN + Holm), H2a (E3.c, four groups beat the aggregate by >= 1 pp); T0b (planted residual and spectral content) must CONFIRM
  H4a (E6, S16) and H5 (E7,
  the correction lowers the physics-alone error by >= 1 pp, Giacomini-White for E7.a with DM descriptive, and beats
  the same-size network without physics). H4a at T0b is PARTIALLY CONFIRMED (never confirmed: r17 says H4a cannot exceed partial support) when at
  least one group with a measurable band has its band-energy error fall >= 10 % relative at the selected eta while the hourly NRMSE grows <= 1 pp
  (H6b non-inferiority holds); NOT CONFIRMED when no group does; INCONCLUSIVE when no band is measurable or the numbers are missing/NaN. The gate
  counts H4a partially confirmed as a pass for T0b (T0b still fails if H5 fails). The hourly NRMSE growth is recorded pooled by E6 (H6b), so the
  per-group reading takes the group's fall from `band_error_by_group` (fallback: `band_detail` summaries) and the pooled growth.
- T1 must REFUTE, each control read from its own world: in each negative control the hypothesis it controls is not confirmed, judged by an equivalence
  test (`stats.equivalence_dm`) within a margin equal to the threshold of that hypothesis (1 pp NRMSE converted to the
  units of the differential). T1a (T1_no_temperature, built on T0a): E0 must fail and H1 must not be confirmed. T1b (T1_no_spectral, T0b minus
  the planted band energy): H4a must not be confirmed. T1c (T1_no_residual, T0b minus the planted residual): H5 must
  not be confirmed. A hypothesis confirmed in its own control means
  the criterion or the generator is defective.
- T2 (built on T0a plus the mismatch) must stay inside its limit: the tau error <= 30 % in S and L (otherwise the physical reading is withdrawn),
  and nothing else: the recovery of the mismatch gap by the hybrid (NRMSE increase of the frozen physics under mismatch over matched T0)
  is a DIAGNOSTIC (`diagnostic.T2.recovery`: removed fraction, gap, hybrid gain) with NO threshold, NO verdict and no effect on the gate parts or reasons (S16).
  This T2 is the MODERATE mismatch (S15). T2_strong (the former, twice as intense constants) is a diagnostic block
  (`t2_strong`): its S and L tau errors and its recovery, with NO verdict and no effect on the rule.

Rule: the gate PASSES only if T0a and T0b confirm (H4a: partially confirmed suffices), T1 refutes and T2 stays inside its limit. A statistic that is undefined
(None from `gw_test` or `equivalence_dm`, or a missing number or record) is `inconclusive`: never confirmed and
never equivalent, and an inconclusive component keeps the gate from passing. The verdict is `pass`, `fail` or
`inconclusive` (nothing failed, something could not be decided).

Records are the JSON the toy run writes under ``Results/toy-gate/<world>/<experiment>.json`` (see `poc.run_toy_gate`);
the per-origin loss differentials the two tests need are added under ``gate_series`` by `collect_series`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .stats import equivalence_dm, gw_test, holm

THRESHOLDS = {
    "tau_error": 0.15,  # H3a, T0 (E8.c): relative error of tau
    "structural_pp": 1.0,  # H1 (E3.a) and H2a (E3.c): margin over the free head / the aggregate, pp of NRMSE
    "band_fall_relative": 0.10,  # H4a (E6.a)
    "hourly_growth_pp": 1.0,  # H4a (E6.b)
    "correction_pp": 1.0,  # H5 (E7.a)
    "tau_limit_t2": 0.30,  # T2: limit of the tau error under mismatch
    "alpha": 0.05,
    "gw_instrument": "constant",
}

CONFIRMED, NOT_CONFIRMED, PARTIAL, INCONCLUSIVE = "confirmed", "not confirmed", "partially confirmed", "inconclusive"
REFUTED = "refuted"  # a negative control in which the hypothesis is not confirmed (the gate wants this)
GROUPS = ("S", "A", "C", "L")
TAU_GROUPS = ("S", "L")  # the groups H3a and the T2 tau limit are judged in (toy gate S12)
DIAGNOSTIC_GROUPS = ("A", "C")  # reported with their error and interval, without threshold or verdict
DIAGNOSTIC_REASON = ("declared diagnostic, no threshold: in the scheduled groups A and C the fitted emitter is a mode-independent single-pole filter and tau is not read there "
                     "(assumption A10 of r17); H3a is stated for S and L")
WORLDS = ("T0a", "T0b", "T1_no_temperature", "T1_no_spectral", "T1_no_residual", "T2")
CONTROLS = {"T1_no_temperature": "T1a", "T1_no_spectral": "T1b", "T1_no_residual": "T1c"}
TOLERANCE = 1e-12  # float slack of the "at least"/"at most" cuts (an exact 15 % must not fail on rounding)


def _num(x):
    """A finite float or None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _at_least(value, threshold):
    return value >= threshold - TOLERANCE


def _at_most(value, threshold):
    return value <= threshold + TOLERANCE


def _row(verdict, *, interval=None, evidence=None, **extra):
    return {"verdict": verdict, "interval": interval, "evidence": evidence or {}, **extra}


# ---------------------------------------------------------------------------------------------------------------
# Margins and series
# ---------------------------------------------------------------------------------------------------------------

def pp_margin(sse_right, count, mean, origins, pp):
    """The per-origin squared-error margin (kWh^2) that equals `pp` percentage points of NRMSE. `sse_right` is the
    total squared error of the reference arm over `count` observations whose measured mean is `mean`, `origins`
    the number of forecast origins the differential is summed over. NRMSE = 100 sqrt(SSE / count) / mean, so a
    left arm whose total SSE is `origins` x margin below the reference sits exactly `pp` points lower. The smaller
    of the two directions (lower and higher by `pp`) is returned, so the equivalence band is never wider than the
    threshold on either side."""
    rmse = float(np.sqrt(sse_right / count))
    delta = pp / 100.0 * mean
    lower = rmse**2 - max(rmse - delta, 0.0) ** 2
    upper = (rmse + delta) ** 2 - rmse**2
    return float(min(lower, upper) * count / origins)


def _windows(campaign, origins, horizon=24):
    return {g: np.stack([np.asarray(campaign.groups[g])[o : o + horizon] for o in origins]) for g in GROUPS}


def _series(left, right, meas, pp):
    """Per-origin differential (left minus right, draws averaged within each origin, summed over the groups) and the
    margin of `pp` points of pooled NRMSE of the right arm, in the same units."""
    d, sse, count, total = 0.0, 0.0, 0, 0.0
    for g in GROUPS:
        lg, rg = np.asarray(left[g], float), np.asarray(right[g], float)
        lg = lg if lg.ndim == 3 else lg[None]
        rg = rg if rg.ndim == 3 else rg[None]
        err_l = np.mean(np.sum((lg - meas[g]) ** 2, axis=2), axis=0)
        err_r = np.mean(np.sum((rg - meas[g]) ** 2, axis=2), axis=0)
        d = d + (err_l - err_r)
        sse += float(err_r.sum())
        count += meas[g].size
        total += float(meas[g].sum())
    return {"differential": [float(x) for x in d], "margin": pp_margin(sse, count, total / count, len(d), pp)}


def collect_series(name, record, campaign, thresholds=None):
    """Per-origin differentials of an experiment record that still holds `draws_by_arm` (before `poc.clean` drops
    it): E3 gives H3a (full minus free head) and E7 gives H7a (hybrid minus physics), each with the margin of its
    threshold. Returns {} for the other experiments."""
    th = {**THRESHOLDS, **(thresholds or {})}
    arms = record.get("draws_by_arm") or {}
    if name == "e3" and "full" in arms and "free_head" in arms:
        meas = _windows(campaign, record["origins"])
        return {"H3a": _series(arms["full"], arms["free_head"], meas, th["structural_pp"])}
    if name == "e7" and "hybrid" in arms and "physics" in arms:
        meas = _windows(campaign, record["origins"])
        return {"H7a": _series(arms["hybrid"], arms["physics"], meas, th["correction_pp"])}
    return {}


# ---------------------------------------------------------------------------------------------------------------
# T0: the hypotheses
# ---------------------------------------------------------------------------------------------------------------

def tau_diagnostic(e8c):
    """A and C of E8.c as a declared diagnostic: relative error and interval, NO threshold, NO verdict, no effect on the gate."""
    groups = (e8c or {}).get("groups") or {}
    return {"groups": {g: {"mean_error": _num((groups.get(g) or {}).get("mean_error")), "interval": (groups.get(g) or {}).get("interval")} for g in DIAGNOSTIC_GROUPS},
            "reason": DIAGNOSTIC_REASON}


def judge_h3a(e8c, threshold):
    """E8.c: the mean relative error of tau at most `threshold` in the gate groups S and L only (the interval of each is
    reported). Confirmed when both are within, partially confirmed when exactly one is, not confirmed when neither is;
    a missing or failed S or L is inconclusive. A and C ride along as `diagnostic` and never enter the verdict."""
    groups = (e8c or {}).get("groups") or {}
    errors = {g: _num((groups.get(g) or {}).get("mean_error")) for g in TAU_GROUPS}
    failed = [g for g in TAU_GROUPS if errors[g] is None or (groups.get(g) or {}).get("fit_failed")]
    evidence = {"threshold": threshold, "groups_read": list(TAU_GROUPS), "mean_error": errors,
                "within": {g: None if errors[g] is None else _at_most(errors[g], threshold) for g in TAU_GROUPS}}
    interval = {g: (groups.get(g) or {}).get("interval") for g in TAU_GROUPS}
    diagnostic = tau_diagnostic(e8c)
    if failed:
        return _row(INCONCLUSIVE, interval=interval, evidence=evidence, diagnostic=diagnostic, reason=f"no usable tau error in {failed}")
    within = [g for g in TAU_GROUPS if evidence["within"][g]]
    verdict = CONFIRMED if len(within) == len(TAU_GROUPS) else PARTIAL if within else NOT_CONFIRMED
    return _row(verdict, interval=interval, evidence=evidence, diagnostic=diagnostic)


def judge_structural(e3, key, th):
    """E3.a (H1, free head) or E3.c (H2a, aggregate): gain >= margin pp of NRMSE and the Holm-adjusted DM+HLN
    test below alpha with the interval of the left-minus-right differential entirely below zero."""
    contrast = ((e3 or {}).get("contrasts") or {}).get(key) or {}
    gain, adjusted = _num(contrast.get("gain_pp")), _num(contrast.get("adjusted_p"))
    interval = contrast.get("interval")
    evidence = {"gain_pp": gain, "margin_pp": th["structural_pp"], "adjusted_p": adjusted, "alpha": th["alpha"], "interval_unit": "kWh^2 per origin"}
    identifiability = ((e3 or {}).get("identifiability") or {}).get("full") or {}
    if any(v.get("identifiable") is False for v in identifiability.values()):
        return _row(INCONCLUSIVE, interval=interval, evidence=evidence, reason="a group of the full arm is not identifiable")
    if gain is None or adjusted is None or not interval or _num(interval[1]) is None:
        return _row(INCONCLUSIVE, interval=interval, evidence=evidence, reason="gain, adjusted p-value or interval missing")
    met = _at_least(gain, th["structural_pp"]) and adjusted < th["alpha"] and interval[1] < 0
    return _row(CONFIRMED if met else NOT_CONFIRMED, interval=interval, evidence=evidence)


def _band(e6):
    arms = (e6 or {}).get("arms") or {}
    eta, zero = _num((arms.get("eta") or {}).get("band_error")), _num((arms.get("eta_zero") or {}).get("band_error"))
    return eta, zero


def relative_fall(e6):
    eta, zero = _band(e6)
    if eta is None or zero is None or zero <= 0:
        return None
    return (zero - eta) / zero


def _no_measurable_band(e6):
    """True when the record shows that no band of the measured series is measurable in any group (the corrected band
    metric returns NaN then): the series has nothing a spectral term could be judged on."""
    detail = (e6 or {}).get("band_detail")
    if not detail:
        return False
    return all(not (detail[arm][g] or {}).get("used_periods") for arm in detail for g in detail[arm])


def _group_band_errors(e6, group):
    """(error without the term, error with it) of one group: the draw means `arms.*.band_error_by_group`, else the `band_detail` summaries."""
    arms = (e6 or {}).get("arms") or {}
    detail = (e6 or {}).get("band_detail") or {}
    out = []
    for arm, key in (("eta_zero", "eta_zero"), ("eta", "eta")):
        value = _num((((arms.get(arm) or {}).get("band_error_by_group")) or {}).get(group))
        if value is None:
            value = _num(((detail.get(key) or {}).get(group) or {}).get("summary"))
        out.append(value)
    return out[0], out[1]


def _band_has_periods(e6, group):
    """False only when the record shows no used period for the group in any arm; True when `band_detail` is absent."""
    detail = (e6 or {}).get("band_detail")
    if not detail:
        return True
    return any(((detail[arm] or {}).get(group) or {}).get("used_periods") for arm in detail)


def judge_h4a(e6, th):
    """E6 (H4a, S16): PARTIALLY CONFIRMED when at least one group with a measurable band has the relative fall of its band-energy
    error (eta against eta = 0, at the selected eta) >= `band_fall_relative` while the hourly NRMSE grows at most `hourly_growth_pp`
    and the non-inferiority test H6b holds; NOT CONFIRMED when no group does; INCONCLUSIVE when no band is measurable or the growth is
    missing. Never CONFIRMED: H4a cannot exceed partial support (r17). E6 records the hourly NRMSE growth only pooled, so each group is
    judged on its own band fall and the pooled growth. A group without an eta selected has eta = eta_0 and falls 0."""
    pooled_fall = relative_fall(e6)
    h6b = (e6 or {}).get("H6b") or {}
    growth = _num(h6b.get("difference_pp"))
    interval = ((e6 or {}).get("H6a") or {}).get("interval")
    selected = (e6 or {}).get("selected_eta") or {}
    per_group = {}
    for g in GROUPS:
        zero, eta = _group_band_errors(e6, g)
        measurable = _band_has_periods(e6, g) and zero is not None and eta is not None and zero > 0
        fall = (zero - eta) / zero if measurable else None
        per_group[g] = {"measurable": measurable, "relative_fall": fall, "band_error_eta_zero": zero, "band_error_eta": eta,
                        "selected_eta": selected.get(g), "met": None if fall is None else _at_least(fall, th["band_fall_relative"])}
    measurable_groups = [g for g in GROUPS if per_group[g]["measurable"]]
    growth_ok = None if growth is None or h6b.get("holds") is None else _at_most(growth, th["hourly_growth_pp"]) and bool(h6b["holds"])
    for g in GROUPS:
        per_group[g]["met"] = None if per_group[g]["met"] is None else bool(per_group[g]["met"] and growth_ok)
    groups_met = [g for g in measurable_groups if per_group[g]["met"]]
    evidence = {"relative_fall": pooled_fall, "min_relative_fall": th["band_fall_relative"], "hourly_growth_pp": growth,
                "max_growth_pp": th["hourly_growth_pp"], "h6b_holds": h6b.get("holds"), "interval_unit": "band error (log units) eta minus eta=0",
                "per_group": per_group, "measurable_groups": measurable_groups, "groups_met": groups_met,
                "reading": "per group: own band-energy fall and the pooled hourly NRMSE growth (E6 records the growth pooled only)"}
    if not measurable_groups or growth_ok is None:
        return _row(INCONCLUSIVE, interval=interval, evidence=evidence, reason="no group with a measurable band, or band error / growth missing")
    return _row(PARTIAL if groups_met else NOT_CONFIRMED, interval=interval, evidence=evidence)


def judge_h5(e7, th):
    """E7: the correction lowers the physics-alone NRMSE by at least `correction_pp` (E7.a, Giacomini-White,
    descriptive DM beside it) and has a lower error than the same-size network without physics (E7.b), the two
    p-values Holm-adjusted together."""
    contrasts = (e7 or {}).get("contrasts") or {}
    gain = _num((e7 or {}).get("gain_pp"))
    series = (((e7 or {}).get("gate_series") or {}).get("H7a") or {}).get("differential")
    h7b = contrasts.get("H7b") or {}
    evidence = {"gain_pp": gain, "threshold_pp": th["correction_pp"], "alpha": th["alpha"], "dm_descriptive_H7a": contrasts.get("H7a"), "h7b": h7b}
    if gain is None or series is None or _num(h7b.get("p_value")) is None or not h7b.get("interval"):
        return _row(INCONCLUSIVE, evidence=evidence, reason="gain, E7.a series or E7.b contrast missing")
    try:
        gw = gw_test(series, 1, instrument=th["gw_instrument"], window="fixed")
    except ValueError:  # too few origins or non-finite values: the test cannot be computed, never confirmed
        return _row(INCONCLUSIVE, interval=(contrasts.get("H7a") or {}).get("interval"), evidence=evidence, reason="Giacomini-White test undefined (invalid series)")
    evidence["gw_H7a"] = gw
    if gw["p_value"] is None:
        return _row(INCONCLUSIVE, interval=(contrasts.get("H7a") or {}).get("interval"), evidence=evidence, reason="Giacomini-White test undefined")
    adjusted = holm([gw["p_value"], float(h7b["p_value"])])
    evidence["adjusted_p"] = {"H7a_gw": adjusted[0], "H7b": adjusted[1]}
    a_ok = _at_least(gain, th["correction_pp"]) and adjusted[0] < th["alpha"] and gw["mean_differential"] < 0
    b_ok = adjusted[1] < th["alpha"] and h7b["interval"][1] < 0
    return _row(CONFIRMED if a_ok and b_ok else NOT_CONFIRMED, interval=(contrasts.get("H7a") or {}).get("interval"), evidence=evidence)


# ---------------------------------------------------------------------------------------------------------------
# T1: the negative controls
# ---------------------------------------------------------------------------------------------------------------

IDENTICAL_FORECASTS = "forecasts identical (corrector discarded): equivalence is exact"


def _equivalence(series, th):
    """equivalence_dm on a recorded differential with its margin; (result or None, reason).

    Explicit rule: a non-empty recorded differential whose every value is exactly 0.0 (compared with equality, no
    tolerance) means the two forecasts are identical, the exact limit case of equivalence, which equivalence_dm cannot
    express (zero variance). It counts as equivalent and the evidence says why. Every other case where the test is
    undefined (too few origins, constant non-zero differential, NaN, missing record) is not equivalent."""
    if not series or series.get("differential") is None or _num(series.get("margin")) is None:
        return None, "series or margin missing"
    values = series["differential"]
    try:
        arr = np.asarray(values, float)
    except (TypeError, ValueError):
        return None, "differential is not numeric"
    if arr.ndim == 1 and arr.size > 0 and bool(np.all(arr == 0.0)):
        return {"method": "identical forecasts (all-zero recorded differential)", "margin": float(series["margin"]), "alpha": th["alpha"],
                "origins": int(arr.size), "mean_differential": 0.0, "p_value": None, "equivalent": True,
                "identical_forecasts": True, "reason": IDENTICAL_FORECASTS}, None
    try:
        result = equivalence_dm(values, series["margin"], 1, alpha=th["alpha"])
    except ValueError:
        return None, "equivalence test undefined (too few origins, non-finite values or invalid margin)"
    if result["equivalent"] is None:
        return result, "equivalence test undefined"
    return result, None


def _control(confirmation, equivalence, reason, interval=None):
    """The control verdict: confirmed if the hypothesis' own rule is met (defective control), refuted if equivalence
    is established, inconclusive when the test is undefined or equivalence is not established."""
    evidence = {"confirmation_rule": confirmation["evidence"], "equivalence": equivalence}
    if confirmation["verdict"] == CONFIRMED:
        return _row("confirmed", interval=interval or confirmation["interval"], evidence=evidence, reason="the hypothesis is confirmed in its own negative control: the criterion or the generator is defective")
    if reason is not None:
        return _row(INCONCLUSIVE, interval=interval or confirmation["interval"], evidence=evidence, reason=reason)
    if equivalence["equivalent"]:
        return _row(REFUTED, interval=interval or confirmation["interval"], evidence=evidence)
    return _row(INCONCLUSIVE, interval=interval or confirmation["interval"], evidence=evidence, reason="not confirmed but equivalence within the margin is not established")


def control_e0(e0):
    """T1a: gate G0 of E0 must FAIL in both gate groups S and L."""
    verdicts = {g: ((e0 or {}).get(g) or {}).get("verdict") for g in ("S", "L")}
    evidence = {"verdict": verdicts}
    if any(v == "gate passed" for v in verdicts.values()):
        return _row("confirmed", evidence=evidence, reason="gate G0 passed without a useful temperature: the control is defective")
    if all(v == "gate failed" for v in verdicts.values()):
        return _row(REFUTED, evidence=evidence)
    return _row(INCONCLUSIVE, evidence=evidence, reason="E0 missing or inconclusive")


def control_h1(e3, th):
    confirmation = judge_structural(e3, "H3a", th)
    series = ((e3 or {}).get("gate_series") or {}).get("H3a")
    result, reason = _equivalence(series, th)
    return _control(confirmation, result, reason)


def control_h4a(e6, th):
    confirmation = judge_h4a(e6, th)
    if confirmation["verdict"] in (CONFIRMED, PARTIAL):  # H4a holds, at least partially, in its own control: defective
        return _control({**confirmation, "verdict": CONFIRMED}, None, None)
    if _no_measurable_band(e6):
        return _row(REFUTED, interval=confirmation["interval"], evidence={"confirmation_rule": confirmation["evidence"], "no_measurable_band": True},
                    reason="no band of the series is measurable beyond the noise floor, so the band-energy error cannot fall")
    interval = ((e6 or {}).get("H6a") or {}).get("interval")
    _, zero = _band(e6)
    if not interval or zero is None or zero <= 0 or _num(interval[0]) is None or _num(interval[1]) is None:
        return _row(INCONCLUSIVE, interval=interval, evidence={"confirmation_rule": confirmation["evidence"]}, reason="band-error interval or reference undefined")
    # E6's band error has no per-origin series (the test block holds two Welch segments), so equivalence_dm cannot run:
    # the equivalence is read from the block-bootstrap interval of the band-error difference lying inside the margin.
    margin = th["band_fall_relative"] * zero
    equivalent = bool(interval[0] > -margin and interval[1] < margin)
    result = {"method": "interval inclusion (block bootstrap of the band-error difference)", "margin": margin, "equivalent": equivalent}
    return _control(confirmation, result, None, interval)


def control_h5(e7, th):
    confirmation = judge_h5(e7, th)
    series = ((e7 or {}).get("gate_series") or {}).get("H7a")
    result, reason = _equivalence(series, th)
    return _control(confirmation, result, reason)


# ---------------------------------------------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------------------------------------------

def judge_t2_tau(e8c, th):
    """E8.c under mismatch with the declared limit: above it the physical reading of tau is withdrawn."""
    row = judge_h3a(e8c, th["tau_limit_t2"])
    if row["verdict"] == INCONCLUSIVE:
        return row
    row["verdict"] = "within limit" if row["verdict"] == CONFIRMED else "physical reading withdrawn"
    if row["verdict"] != "within limit":
        row["reason"] = "the tau error exceeds the declared limit under mismatch: the physical reading of the time constant is withdrawn"
    return row


def t2_recovery_diagnostic(gap, e7):
    """Fraction of the gap (NRMSE increase of the frozen physics under mismatch over matched T0, pp) that the hybrid removes: the
    physics-minus-hybrid NRMSE of E7 on the T2 world over the gap. A DIAGNOSTIC (S16): NO threshold, NO verdict, no effect on the gate.
    `removed_fraction` is None without a positive gap or without both numbers."""
    gap_pp, gain = _num((gap or {}).get("mean")), _num((e7 or {}).get("gain_pp"))
    fraction = gain / gap_pp if gap_pp is not None and gain is not None and gap_pp > 0 else None
    return {"world": "T2", "gap_pp": gap_pp, "hybrid_gain_pp": gain, "removed_fraction": None if fraction is None else float(fraction),
            "per_group_gap_pp": (gap or {}).get("per_group"),
            "reason": "diagnostic only, no verdict and no effect on the gate rule: the corrector reads only exogenous inputs and is discarded unless it gains 1 pp, so it may be unable to compensate a structural mismatch"}


def t2_strong_diagnostic(record):
    """T2_strong (the former, stronger mismatch) as a declared diagnostic: the S and L tau errors and the recovery of the
    gap by the hybrid, A and C beside them. NO verdict, no threshold and no effect on the gate; missing records give None."""
    record = record or {}
    groups = (record.get("e8c") or {}).get("groups") or {}
    gap, gain = _num((record.get("mismatch_gap") or {}).get("mean")), _num((record.get("e7") or {}).get("gain_pp"))
    fraction = gain / gap if gap is not None and gain is not None and gap > 0 else None
    return {
        "world": "T2_strong", "groups_read": list(TAU_GROUPS),
        "tau_error": {g: _num((groups.get(g) or {}).get("mean_error")) for g in TAU_GROUPS},
        "tau_interval": {g: (groups.get(g) or {}).get("interval") for g in TAU_GROUPS},
        "recovery": {"gap_pp": gap, "hybrid_gain_pp": gain, "removed_fraction": None if fraction is None else float(fraction)},
        "diagnostic": tau_diagnostic(record.get("e8c")),
        "reason": "diagnostic only, no verdict and no effect on the gate rule: T2_strong is the former, stronger mismatch (twice the intensity of the T2 the gate reads)",
    }


# ---------------------------------------------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------------------------------------------

def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _combine(rows, good):
    """pass / fail / inconclusive over a list of verdicts: any verdict that is neither `good` nor inconclusive fails."""
    verdicts = [r["verdict"] for r in rows]
    if any(v not in (*good, INCONCLUSIVE) for v in verdicts):
        return "fail"
    return "inconclusive" if any(v == INCONCLUSIVE for v in verdicts) else "pass"


def _worst(*parts):
    """The worst of several pass / fail / inconclusive parts."""
    return "fail" if "fail" in parts else "inconclusive" if "inconclusive" in parts else "pass"


def _in(world, rows):
    """Tag every row with the world it was read from."""
    for row in rows.values():
        row["world"] = world
    return rows


def evaluate_gate(records, thresholds=None):
    """The gate record from `records[world][experiment]` (worlds T0a, T0b, T1_no_temperature, T1_no_spectral,
    T1_no_residual, T2). H1, H2a and H3a are read from T0a, H4a and H5 from T0b, each control from its own world and
    every row says which world it came from (`world`). Returns hypotheses (T0a and T0b), controls (T1), t2, the gate
    verdict with its reasons and the exact inputs (thresholds, the scalar evidence per judgement and a digest of
    every input record)."""
    th = {**THRESHOLDS, **(thresholds or {})}
    world = lambda name: records.get(name) or {}
    t0a, t0b = world("T0a"), world("T0b")
    from_t0a = _in("T0a", {
        "H3a": judge_h3a(t0a.get("e8c"), th["tau_error"]),
        "H1": judge_structural(t0a.get("e3"), "H3a", th),
        "H2a": judge_structural(t0a.get("e3"), "H3c", th),
    })
    from_t0b = _in("T0b", {"H4a": judge_h4a(t0b.get("e6"), th), "H5": judge_h5(t0b.get("e7"), th)})
    hypotheses = {k: from_t0a[k] if k in from_t0a else from_t0b[k] for k in ("H3a", "H1", "H2a", "H4a", "H5")}
    controls = {
        "T1a_no_temperature": _in("T1_no_temperature", {"E0": control_e0(world("T1_no_temperature").get("e0")), "H1": control_h1(world("T1_no_temperature").get("e3"), th)}),
        "T1b_no_spectral": _in("T1_no_spectral", {"H4a": control_h4a(world("T1_no_spectral").get("e6"), th)}),
        "T1c_no_residual": _in("T1_no_residual", {"H5": control_h5(world("T1_no_residual").get("e7"), th)}),
    }
    t2 = _in("T2", {"tau": judge_t2_tau(world("T2").get("e8c"), th)})
    t2_recovery = t2_recovery_diagnostic(world("T2").get("mismatch_gap"), world("T2").get("e7"))
    control_rows = [r for c in controls.values() for r in c.values()]
    parts = {
        "T0a": _combine(list(from_t0a.values()), (CONFIRMED,)),
        "T0b": _worst(_combine([from_t0b["H4a"]], (CONFIRMED, PARTIAL)), _combine([from_t0b["H5"]], (CONFIRMED,))),  # H4a partial is a pass (S16)
        "T1": _combine(control_rows, (REFUTED,)),
        "T2": _combine(list(t2.values()), ("within limit",)),
    }
    reasons = []
    for label, rows in (("T0a", from_t0a), ("T0b", from_t0b), ("T2", t2)):
        for key, row in rows.items():
            if row["verdict"] not in (CONFIRMED, "within limit") and not (key == "H4a" and row["verdict"] == PARTIAL):
                reasons.append(f"{label} {key}: {row['verdict']}" + (f" ({row['reason']})" if row.get("reason") else ""))
    for name, group in controls.items():
        for key, row in group.items():
            if row["verdict"] != REFUTED:
                reasons.append(f"T1 {name} {key}: {row['verdict']}" + (f" ({row['reason']})" if row.get("reason") else ""))
    verdict = "fail" if "fail" in parts.values() else "inconclusive" if "inconclusive" in parts.values() else "pass"
    withdrawn = t2["tau"]["verdict"] == "physical reading withdrawn"
    t2_strong = t2_strong_diagnostic(world("T2_strong"))
    diagnostic = {"T0a": hypotheses["H3a"].get("diagnostic"), "T2": {**t2["tau"].get("diagnostic", {}), "recovery": t2_recovery}, "T2_strong": t2_strong}
    return {
        "schema": 1, "protocol": "v11", "level": "T",
        "hypotheses": hypotheses, "controls": controls, "t2": t2, "t2_diagnostic": diagnostic["T2"], "t2_strong": t2_strong, "diagnostic": diagnostic,
        "gate": {"verdict": verdict, "parts": parts, "reasons": reasons, "physical_reading_withdrawn": withdrawn,
                 "tau_groups": list(TAU_GROUPS), "tau_diagnostic_groups": list(DIAGNOSTIC_GROUPS),
                 "worlds": {"H1": "T0a", "H2a": "T0a", "H3a": "T0a", "H4a": "T0b", "H5": "T0b", "T1a": "T1_no_temperature",
                            "T1b": "T1_no_spectral", "T1c": "T1_no_residual", "T2": "T2"},
                 "rule": "pass only if T0a and T0b confirm their hypotheses (H4a at T0b counts partial support as a pass, it cannot be confirmed; H3a and the T2 tau limit read in S and L only; A and C are a diagnostic without threshold), every T1 control refutes its own and T2 stays inside its declared tau limit (the T2 recovery of the mismatch gap is a diagnostic without threshold, verdict or effect on the gate); undefined statistics are inconclusive"},
        "inputs": {"thresholds": th, "records_sha256": {w: {e: _digest(r) for e, r in (records.get(w) or {}).items()} for w in records}},
    }


WORLD_RECORDS = {"T0a": ("e8c", "e3"), "T0b": ("e6", "e7"), "T1_no_temperature": ("e0", "e3"), "T1_no_spectral": ("e6",),
                 "T1_no_residual": ("e7",), "T2": ("e8c", "e7", "mismatch_gap"), "T2_strong": ("e8c", "e7", "mismatch_gap")}


def read_records(base):
    """`base`/<world>/<experiment>.json for the worlds and experiments the gate reads; absent files are skipped."""
    out = {}
    for w, names in WORLD_RECORDS.items():
        for name in names:
            path = Path(base) / w / f"{name}.json"
            if path.exists():
                out.setdefault(w, {})[name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def run_gate(base, thresholds=None):
    """Read the records under `base` (``Results/toy-gate``), write ``base``/gate.json and return the gate record."""
    result = evaluate_gate(read_records(base), thresholds)
    out = Path(base) / "gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
    return result
