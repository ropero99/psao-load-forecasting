"""E14.c of protocol v23: the LightGBM tuned by Optuna, recursive with 168 lags (pi5rc_Benchmark.tuned_lightgbm).

A small synthetic unit and a reduced trial budget; the declared 50 trials never run here."""

from __future__ import annotations

import types

import numpy as np
import pytest

from pi5rc import assimilation as asm
from pi5rc_Benchmark import tuned_lightgbm as tl


def _unit(seed=0, n=24 * 34):
    rng = np.random.default_rng(seed)
    stamps = np.datetime64("2024-01-01T00", "h") + np.arange(n).astype("timedelta64[h]")
    hour = np.arange(n) % 24
    weather = 27 + 3 * np.cos(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 0.5, n)
    load = 5 + 2 * ((hour >= 7) & (hour < 19)) + 0.3 * weather + rng.normal(0, 0.2, n)
    fit_mask = np.zeros(n, bool)
    fit_mask[168:24 * 24] = True
    origins = {"validation": np.arange(24 * 24, 24 * 29, 24), "test": np.arange(24 * 29, n - 23, 24)}
    campaign = types.SimpleNamespace(groups={"S": load})
    return {"name": "u", "regime": "always_conditioned", "campaign": campaign, "group": "S", "inputs": weather,
            "calendar": asm.calendar_design(stamps), "fit_mask": fit_mask, "valid": None, "origins": origins}


DRAWS = [{"seed": 0, "repetition": 0, "effective_seed": 11}, {"seed": 0, "repetition": 1, "effective_seed": 12}]


@pytest.fixture(scope="module")
def run():
    unit = _unit()
    return unit, tl.unit_arm(unit, DRAWS, n_trials=3)


def test_the_declared_search_constants():
    assert tl.TRIALS == 50 and tl.SAMPLER_SEED == 42 and tl.LAGS == 168
    space = tl.SEARCH_SPACE
    assert space["num_leaves"] == (8, 256, True) and space["learning_rate"] == (0.01, 0.3, True)
    assert space["n_estimators"] == (100, 1000, False) and space["min_child_samples"] == (5, 100, False)
    assert space["feature_fraction"] == (0.5, 1.0, False) and space["bagging_fraction"] == (0.5, 1.0, False)
    assert space["lambda_l2"] == (1e-8, 10.0, True)


def test_the_search_respects_the_trial_budget_and_the_declared_space(run):
    unit, out = run
    assert out["error"] is None
    for mode in tl.MODES:
        search = out["search"][mode]
        assert search["n_trials"] == 3 and len(search["trials"]) == 3
        assert search["sampler"] == {"name": "TPESampler", "seed": 42} and search["pruner"] is None
        best = search["best_params"]
        for name, (low, high, _) in tl.SEARCH_SPACE.items():
            assert low <= best[name] <= high
        assert search["best_value"] == min(t["value"] for t in search["trials"])
        assert out["preds"][mode].shape == (len(DRAWS), len(unit["origins"]["test"]), 24)


def test_the_search_and_the_draws_are_deterministic_for_a_fixed_seed(run):
    unit, out = run
    again = tl.unit_arm(unit, DRAWS, n_trials=3)
    for mode in tl.MODES:
        assert again["search"][mode]["best_params"] == out["search"][mode]["best_params"]
        assert np.array_equal(again["preds"][mode], out["preds"][mode])
    assert not np.array_equal(out["preds"]["day_ahead"][0], out["preds"]["day_ahead"][1]) or \
        out["search"]["day_ahead"]["best_params"]["bagging_fraction"] == 1.0  # the draw seed reaches the model


def test_day_ahead_is_recursive_and_reads_no_load_at_or_after_the_origin(run):
    unit, out = run
    load = unit["campaign"].groups["S"]
    settings = out["search"]["day_ahead"]["best_params"]
    exog = tl.exogenous(unit)
    booster = tl.fit_model(settings, load, exog, tl.training_targets(load, unit["fit_mask"]), seed=11)
    o = int(unit["origins"]["test"][0])
    day = tl.predict(booster, load, exog, [o], "day_ahead")[0]
    series = load.copy()
    for h in range(24):  # each step reads the previous steps' own forecasts as its lags
        x = np.concatenate((series[o + h - np.arange(1, 169)], exog[o + h]))[None]
        series[o + h] = booster.predict(x)[0]
        assert day[h] == pytest.approx(series[o + h])
    later = load.copy()
    later[o:] += 50.0
    assert np.array_equal(tl.predict(booster, later, exog, [o], "day_ahead")[0], day)
    one = tl.predict(booster, load, exog, [o], "one_step")[0]
    x = np.concatenate((load[o + 5 - np.arange(1, 169)], exog[o + 5]))[None]
    assert one[5] == pytest.approx(booster.predict(x)[0])
