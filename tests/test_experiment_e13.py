"""E13 of protocol v19: where the linear structure stops travelling (pi5rc_Benchmark.experiment_e13).

Fast: tiny synthetic heat-pump-like units, one draw, black boxes replaced by deterministic stand-ins; the declared
campaign and the real datasets never run here."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc_Benchmark import experiment_e10 as e10
from pi5rc_Benchmark import experiment_e13 as e13
from pi5rc_Benchmark.data_loader import Campaign

WARM, TRAIN, VAL, TEST = 168, 24 * 60, 24 * 20, 24 * 21


def _tiny_unit(name, seed=0, masked=False, nzertf=False):
    """A heat-pump-like group: near zero inside a 16-24 C band, linear degree-hours outside it, AR(1) noise."""
    rng = np.random.default_rng(seed)
    n = WARM + TRAIN + VAL + TEST
    hour = np.arange(n)
    stamps = np.datetime64("2024-01-01T00", "h") + hour.astype("timedelta64[h]")
    outdoor = 20 + 12 * np.sin(2 * np.pi * hour / (24 * 40)) + 4 * np.cos(2 * np.pi * (hour % 24 - 15) / 24)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 0.03)
    load = 0.3 * np.maximum(0, 16 - outdoor) + 0.2 * np.maximum(0, outdoor - 24) + np.abs(noise)
    blocks = {"train": slice(WARM, WARM + TRAIN), "validation": slice(WARM + TRAIN, WARM + TRAIN + VAL),
              "test": slice(WARM + TRAIN + VAL, n)}
    campaign = Campaign(timestamps=stamps, groups={"S": load}, outdoor=outdoor, outdoor_source=np.full(n, "synthetic"),
                        blocks=blocks, splits={})
    valid = None
    if masked:
        valid = np.ones(n, bool)
        valid[WARM + 100:WARM + 110] = False  # a masked stretch inside the training block, read causally
    fit_mask = np.zeros(n, bool)
    fit_mask[blocks["train"]] = True
    if valid is not None:
        fit_mask &= valid
    origins = {b: np.arange(blocks[b].start, blocks[b].stop - 23, 24) for b in ("validation", "test")}
    extra = {"dataset": "nzertf", "month_labels": np.where((hour // 720) % 3 == 0, "heating",
                                                           np.where((hour // 720) % 3 == 1, "cooling", "other"))} if nzertf else {}
    return e10._unit(name, "always_conditioned", campaign, "S", outdoor, asm.calendar_design(stamps), fit_mask, origins,
                     valid=valid, **extra)


def _fake_baselines(campaign, name, mode, effective_seed, origins, *, groups=None, valid=None, **_):
    out = {}
    for g in groups:
        s = np.asarray(campaign.groups[g], float)
        targets = np.asarray(origins)[:, None] + np.arange(24)
        lag = targets - 1 if mode == "one_step" else targets - 24
        scale = {"persistence": 0.0, "lightgbm": 0.02, "dlinear": 0.2, "mlp_data_only_simple": 0.4}[name]
        out[g] = s[lag] + scale * np.random.default_rng(effective_seed).normal(size=targets.shape)
    return out


# excess_uses_mean_over_draws_of_box_squared_error
def test_excess_is_our_squared_error_minus_the_mean_over_draws_of_the_box_squared_error():
    meas = np.array([[1.0, 2.0]])
    ours = np.array([[1.5, 2.0]])
    box = np.array([[[0.0, 2.0]], [[2.0, 2.0]]])  # draws whose mean is exact but whose errors are not
    np.testing.assert_allclose(e13.excess(ours, box, meas), [[0.25 - 1.0, 0.0]])
    # A deterministic box is one draw.
    np.testing.assert_allclose(e13.excess(ours, box[0], meas), [[0.25 - 1.0, 0.0]])


# near_zero_threshold_from_training_block
def test_near_zero_threshold_is_five_per_cent_of_the_training_95th_percentile_only():
    load = np.arange(200, dtype=float)
    mask = np.zeros(200, bool)
    mask[:100] = True
    assert e13.near_zero_threshold(load, mask) == pytest.approx(0.05 * np.percentile(load[:100], 95))
    changed = load.copy()
    changed[100:] = 1e6  # the validation and test hours never move the threshold
    assert e13.near_zero_threshold(changed, mask) == e13.near_zero_threshold(load, mask)


# switching_defined_against_previous_hour
def test_switching_hours_are_those_whose_load_state_differs_from_the_previous_hour():
    series = np.array([0.0, 0.0, 5.0, 5.0, 0.0, np.nan, 5.0, 5.0])
    targets = np.arange(1, 8)[None]
    state = e13.load_states(series, 1.0)
    np.testing.assert_array_equal(state, ["near_zero", "near_zero", "active", "active", "near_zero", "", "active", "active"])
    labels = e13.switching_labels(series, targets, 1.0)
    # hour 6 follows an unknown state, so its switch is not demonstrated: it counts with the rest.
    np.testing.assert_array_equal(labels[0], ["rest", "switching", "rest", "switching", "rest", "rest", "rest"])


# shares_sum_to_one_within_stratifier
def test_strata_shares_of_hours_and_of_excess_each_sum_to_one_within_a_stratifier():
    rng = np.random.default_rng(0)
    exc = rng.normal(0.5, 1.0, (5, 24))
    exc[0, 3] = np.nan  # an unscored hour belongs to no stratum
    labels = {"load_state": (np.where(rng.random((5, 24)) < 0.3, "near_zero", "active"), e13.STRATA["load_state"]),
              "outdoor_tercile": (rng.choice(["lower", "middle", "upper"], (5, 24)), e13.STRATA["outdoor_tercile"])}
    rows = e13.strata_rows(exc, labels)
    for stratifier in labels:
        mine = [r for r in rows if r["stratifier"] == stratifier]
        assert [r["stratum"] for r in mine] == list(e13.STRATA[stratifier])
        assert sum(r["share_hours"] for r in mine) == pytest.approx(1.0)
        assert sum(r["share_excess"] for r in mine) == pytest.approx(1.0)
        assert sum(r["hours"] for r in mine) == 5 * 24 - 1
        assert sum(r["excess"] for r in mine) == pytest.approx(np.nansum(exc))


def test_stratum_labels_use_training_terciles_and_declared_months_at_nzertf_only():
    unit = _tiny_unit("Y1", nzertf=True)
    targets = unit["origins"]["test"][:, None] + np.arange(24)
    labels = e13.stratum_labels(unit, targets)
    assert set(labels) == {"load_state", "switching", "outdoor_tercile", "season"}
    outdoor = unit["inputs"][unit["fit_mask"]]
    low, high = np.percentile(outdoor, [100 / 3, 200 / 3])
    t = unit["inputs"][targets]
    np.testing.assert_array_equal(labels["outdoor_tercile"] == "lower", t < low)
    np.testing.assert_array_equal(labels["outdoor_tercile"] == "upper", t >= high)
    months = unit["month_labels"][targets]
    np.testing.assert_array_equal(labels["season"], np.where(months == "other", "shoulder", months))
    assert "season" not in e13.stratum_labels(_tiny_unit("N2"), targets)


# balance_chosen_on_validation_only
def test_balance_temperatures_are_chosen_on_validation_and_ignore_the_test_block():
    pairs = [(12.0, 20.0), (16.0, 24.0), (20.0, 22.0)]
    unit = _tiny_unit("u1", seed=1)
    prepared = {"u1": e13.prepare(unit)}
    chosen = e13.select_balance(prepared, ("u1",), pairs)
    for mode in e13.MODES:
        assert (chosen[mode]["t_heat"], chosen[mode]["t_cool"]) == (16.0, 24.0)  # the generating band
        assert chosen[mode]["t_heat"] <= chosen[mode]["t_cool"]
    perturbed = _tiny_unit("u1", seed=1)
    load = perturbed["campaign"].groups["S"]
    load[perturbed["campaign"].blocks["test"]] += 50 * np.random.default_rng(9).random(TEST)
    again = e13.select_balance({"u1": e13.prepare(perturbed)}, ("u1",), pairs)
    for mode in e13.MODES:
        assert again[mode] == chosen[mode]


@pytest.fixture(scope="module")
def tiny_run():
    units = {"Y1": _tiny_unit("Y1", seed=2, masked=True, nzertf=True), "N2": _tiny_unit("N2", seed=3)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e13, "_units_of", lambda level, root: units)
        patch.setattr(e10, "baseline_predictions", _fake_baselines)
        record = e13.run_e13("unused", levels=("P",), draws=e10.draw_seeds()[:1])
    return record, units


def test_run_e13_record_is_exploratory_and_json_native(tiny_run):
    record, _ = tiny_run
    json.dumps(record, allow_nan=False)  # NaN became None
    assert record["experiment"] == "E13" and record["verdict"] is None and "note" in record
    level = record["levels"]["P"]
    assert set(level) >= {"strongest_box", "strata", "signature"}
    for mode in e13.MODES:
        assert level["strongest_box"][mode]["box"] == "lightgbm"  # the closest stand-in on validation
        assert level["signature"][mode]["t_heat"] <= level["signature"][mode]["t_cool"]


# strongest_box_chosen_as_e10
def test_strongest_box_is_e10s_choice_on_the_level_validation_block(tiny_run):
    record, units = tiny_run
    ours = {u: e10.unit_arms(spec) for u, spec in units.items()}
    for mode in e13.MODES:
        val = {}
        for box in e13.BOXES:
            val[box] = {}
            for u, spec in units.items():
                origins = spec["origins"]["validation"]
                pred = _fake_baselines(spec["campaign"], box, mode, e10.draw_seeds()[0]["effective_seed"], origins,
                                       groups=("S",))["S"]
                val[box][u] = pred[None]
        expected = e10.strongest_box(val, {u: ours[u]["meas"]["validation"] for u in units}, tuple(units))
        assert record["levels"]["P"]["strongest_box"][mode]["box"] == expected["box"]


def test_strata_rows_cover_every_unit_mode_and_stratifier(tiny_run):
    record, _ = tiny_run
    rows = record["levels"]["P"]["strata"]
    for u, stratifiers in (("Y1", {"load_state", "switching", "outdoor_tercile", "season"}),
                           ("N2", {"load_state", "switching", "outdoor_tercile"})):
        for mode in e13.MODES:
            mine = [r for r in rows if r["unit"] == u and r["mode"] == mode]
            assert {r["stratifier"] for r in mine} == stratifiers
            for s in stratifiers:
                assert sum(r["share_hours"] for r in mine if r["stratifier"] == s) == pytest.approx(1.0)


def test_signature_rows_report_three_arms_per_unit_and_pooled(tiny_run):
    record, _ = tiny_run
    sig = record["levels"]["P"]["signature"]
    for mode in e13.MODES:
        row = sig[mode]
        assert set(row["units"]) == {"Y1", "N2"}
        for scores in list(row["units"].values()) + [row["pooled"]]:
            assert set(scores["nrmse"]) == {"assimilated", "signature", "strongest_box"}
            assert all(v is not None and v > 0 for v in scores["nrmse"].values())
        # On heat-pump-like data the hinge columns explain what the linear base cannot.
        assert row["pooled"]["nrmse"]["signature"] < row["pooled"]["nrmse"]["assimilated"]


def test_report_rows_follow_the_expected_report_tables(tiny_run):
    record, _ = tiny_run
    tables = e13.report_rows(record)
    assert set(tables) == {"strata", "signature"}
    assert set(tables["strata"][0]) == {"level", "unit", "mode", "stratifier", "stratum", "share_hours", "share_excess"}
    assert set(tables["signature"][0]) == {"level", "unit", "mode", "assimilated_nrmse", "signature_nrmse",
                                           "strongest_box_nrmse", "strongest_box", "t_heat", "t_cool"}
    assert {r["unit"] for r in tables["signature"]} == {"Y1", "N2", "pooled"}
