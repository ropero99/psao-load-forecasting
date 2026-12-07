"""E14.c of protocol v23: a LightGBM tuned by Optuna, with 168 lagged loads and the recursive multi-step strategy of
the BuildingsBench LightGBM script, the calendar of (Exp. E10) and the inputs of the target hour.

Inputs of a target hour t: the loads at t-1 .. t-168, the calendar columns of `assimilation.calendar_design` (the
one-hot of hour of day by day type and, where the group has one, the nominal schedule; the constant column is
dropped) and the unit's inputs at t (the outdoor temperature; the Annex 71 cases also carry the mean setpoint, the
same information the PSAO reads). One one-step-ahead learner per mode: one-step reads the measured loads up to the
hour before each target; day-ahead runs the learner recursively from the origin, each step reading the previous steps'
own forecasts as its most recent lags. Training rows: the targets of the training block (`unit['fit_mask']`) whose
168 lags exist; masked loads inside the lags are filled from the past alone (`baselines.fill_masked_load`, and
`baselines.causal_series` per origin), as the in-house baselines do.

Search (v23 Parameters table): Optuna 5.1.0, TPE sampler with seed 42, 50 trials, no pruning; objective the NRMSE of
that mode on the validation origins of the unit, each trial fitted on the training block. Declared space: number of
leaves 8-256 (log), learning rate 0.01-0.3 (log), trees 100-1000, minimum child samples 5-100, feature fraction 0.5-1.0,
bagging fraction 0.5-1.0 with bagging frequency 1, L2 penalty 1e-8-10 (log). Every fit is deterministic: one thread,
`deterministic=True`, row-wise histograms and a fixed seed (SEARCH_SEED during the search; the effective seed of each
of the 20 declared draws for the test forecasts at the selected settings).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "experiments-experimental-protocol-for-a-physics-informed-5r1c-load-model-v23.md",
    "sections": ["E14", "Hyperparameter search", "Baselines"],
    "experiments": ["E14"],
    "invariants": [
        "trial_budget_is_respected",
        "search_is_deterministic_for_a_fixed_seed",
        "day_ahead_is_recursive_and_causal",
    ],
}

import time

import numpy as np

from pi5rc import assimilation as asm

from .baselines import causal_series, fill_masked_load
from .stats import nrmse

MODES = ("one_step", "day_ahead")
LAGS = 168
TRIALS = 50
SAMPLER_SEED = 42
SEARCH_SEED = 0  # the LightGBM seed of every trial (design decision: the search compares settings, not seeds)
SEARCH_SPACE = {  # name: (low, high, log scale); trees and child samples are integers
    "num_leaves": (8, 256, True),
    "learning_rate": (0.01, 0.3, True),
    "n_estimators": (100, 1000, False),
    "min_child_samples": (5, 100, False),
    "feature_fraction": (0.5, 1.0, False),
    "bagging_fraction": (0.5, 1.0, False),
    "lambda_l2": (1e-8, 10.0, True),
}
INTEGER = ("num_leaves", "n_estimators", "min_child_samples")


def exogenous(unit):
    """Calendar (without the constant) and inputs of every hour, (n, k)."""
    inputs = asm._columns(unit["inputs"])
    return np.column_stack((np.asarray(unit["calendar"], dtype=float)[:, 1:], inputs))


def _usable(series, valid):
    ok = np.isfinite(series)
    return ok if valid is None else ok & np.asarray(valid, dtype=bool)


def training_targets(series, fit_mask, valid=None):
    """Targets of the training block with all 168 lags inside the series."""
    t = np.flatnonzero(np.asarray(fit_mask, dtype=bool) & _usable(np.asarray(series, float), valid))
    return t[t >= LAGS]


def _features(series, exog, targets):
    targets = np.asarray(targets, dtype=int)
    return np.column_stack((series[targets[:, None] - np.arange(1, LAGS + 1)[None, :]], exog[targets]))


def _params(settings, seed):
    return {"objective": "regression", "num_leaves": int(settings["num_leaves"]),
            "learning_rate": float(settings["learning_rate"]), "min_data_in_leaf": int(settings["min_child_samples"]),
            "feature_fraction": float(settings["feature_fraction"]), "bagging_fraction": float(settings["bagging_fraction"]),
            "bagging_freq": 1, "lambda_l2": float(settings["lambda_l2"]), "num_threads": 1, "deterministic": True,
            "force_row_wise": True, "verbose": -1, "seed": int(seed)}


def fit_model(settings, series, exog, targets, seed, valid=None):
    """A LightGBM booster at `settings` trained on `targets` (training block only: the series is cut at the last
    target and its masked hours filled from the past)."""
    import lightgbm as lgb

    series = np.asarray(series, dtype=float)
    stop = int(np.max(targets)) + 1
    known = fill_masked_load(series[:stop], _usable(series[:stop], None if valid is None else valid[:stop]))
    x, y = _features(known, exog, targets), known[targets]
    return lgb.train(_params(settings, seed), lgb.Dataset(x, y), num_boost_round=int(settings["n_estimators"]))


def _forecast_batch(booster, series, exog, origins, mode):
    origins = np.asarray(origins, dtype=int)
    if mode == "one_step":
        targets = origins[:, None] + np.arange(asm.HORIZON)
        return booster.predict(_features(series, exog, targets.ravel())).reshape(targets.shape)
    buf = np.column_stack([series[origins[:, None] - LAGS + np.arange(LAGS)[None, :]],
                           np.zeros((len(origins), asm.HORIZON))])
    out = np.empty((len(origins), asm.HORIZON))
    for h in range(asm.HORIZON):  # lag 1 is the last column of the window, i.e. the previous step's own forecast
        lags = buf[:, h:h + LAGS][:, ::-1]
        out[:, h] = booster.predict(np.column_stack((lags, exog[origins + h])))
        buf[:, LAGS + h] = out[:, h]
    return out


def predict(booster, series, exog, origins, mode, valid=None):
    """(origins, 24) forecasts; with `valid` each origin reads its own causal series (masked past filled)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    series = np.asarray(series, dtype=float)
    ok = _usable(series, valid)
    if ok.all():
        return _forecast_batch(booster, series, exog, origins, mode)
    return np.vstack([_forecast_batch(booster, causal_series(series, ok, int(o)), exog, [int(o)], mode)
                      for o in np.asarray(origins, dtype=int)])


def _suggest(trial):
    out = {}
    for name, (low, high, log) in SEARCH_SPACE.items():
        if name in INTEGER:
            out[name] = trial.suggest_int(name, low, high, log=log)
        else:
            out[name] = trial.suggest_float(name, low, high, log=log)
    return out


def search(series, exog, targets, val_origins, val_meas, mode, *, n_trials=TRIALS, valid=None):
    """The declared Optuna search of one unit and mode: TPE seed 42, `n_trials` trials, no pruning, objective the
    validation NRMSE of that mode."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        settings = _suggest(trial)
        booster = fit_model(settings, series, exog, targets, SEARCH_SEED, valid)
        return nrmse(predict(booster, series, exog, val_origins, mode, valid), val_meas)

    clock = time.perf_counter()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED),
                                pruner=optuna.pruners.NopPruner())
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    return {"best_params": dict(study.best_params), "best_value": float(study.best_value), "n_trials": len(study.trials),
            "trials": [{"number": t.number, "value": float(t.value), "params": dict(t.params)} for t in study.trials],
            "sampler": {"name": "TPESampler", "seed": SAMPLER_SEED}, "pruner": None, "search_seed": SEARCH_SEED,
            "seconds": time.perf_counter() - clock}


def unit_arm(unit, draws, *, n_trials=TRIALS):
    """E14.c of one unit: per mode the search on the validation block, then one fit per declared draw at the selected
    settings and its test forecasts, (draws, origins, 24). A failing search or fit is recorded, never dropped."""
    clock = time.perf_counter()
    load = np.asarray(unit["campaign"].groups[unit["group"]], dtype=float)
    valid = unit["valid"]
    exog = exogenous(unit)
    out = {"search": {}, "preds": None, "error": None, "seconds": None}
    try:
        targets = training_targets(load, unit["fit_mask"], valid)
        val_origins = np.asarray(unit["origins"]["validation"], dtype=int)
        val_meas = load[val_origins[:, None] + np.arange(asm.HORIZON)]
        preds = {}
        for mode in MODES:
            out["search"][mode] = search(load, exog, targets, val_origins, val_meas, mode, n_trials=n_trials,
                                         valid=valid)
            settings = out["search"][mode]["best_params"]
            preds[mode] = np.stack([predict(fit_model(settings, load, exog, targets, d["effective_seed"], valid), load,
                                            exog, unit["origins"]["test"], mode, valid) for d in draws])
        out["preds"] = preds
    except Exception as error:  # noqa: BLE001 - a failing comparator counts toward the inconclusive rule of v23
        out["error"] = f"{type(error).__name__}: {error}"
    out["seconds"] = time.perf_counter() - clock
    return out


__all__ = ["LAGS", "MODES", "SAMPLER_SEED", "SEARCH_SPACE", "TRIALS", "exogenous", "fit_model", "predict", "search",
           "training_targets", "unit_arm"]
