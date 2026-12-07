"""Simple data-only MLP arm of E1 and E2 (protocol v11, S13): 2x16 tanh, Huber, weight decay, training-block
normalisation, early stopping on validation, the inputs LightGBM and DLinear receive and no more.

Small sizes only: a synthetic campaign of 20 weeks, a handful of epochs."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc_Benchmark.baselines import CONTEXT, HORIZON
from pi5rc_Benchmark.experiments import (
    BASELINES,
    MLP_SIMPLE,
    baseline_predictions,
    regime_significance,
    run_forecast_experiment,
    significance,
)
from pi5rc_Benchmark.mlp_data_only import (
    fit_mlp_data_only,
    fit_mlp_data_only_windows,
    fit_predict_mlp_simple,
    mlp_simple_inputs,
    predict_mlp_data_only_windows,
    trainable_parameter_count,
)
from pi5rc_Benchmark.stats import holm

WEEKS = 12
N = 24 * 7 * WEEKS
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)
HOUR = np.arange(N) % 24
TEMP = 22 + 5 * np.sin(np.arange(N) / 19.0)
TRAIN = slice(0, 24 * 7 * 8)
VAL = slice(TRAIN.stop, TRAIN.stop + 24 * 7)
TEST = slice(VAL.stop, N)
BLOCKS = {"train": TRAIN, "validation": VAL, "test": TEST}
ORIGINS = [TEST.start + 24 * i for i in range(6)]
FAST = {"max_epochs": 15, "patience": 5}


def _series(seed=0):
    rng = np.random.default_rng(seed)
    base = np.where((HOUR >= 6) & (HOUR < 18), 11.0, 1.0)
    return base + 0.1 * (TEMP - 22) + 0.05 * rng.normal(size=N)


def _campaign():
    s = _series()
    return SimpleNamespace(timestamps=STAMPS, groups={g: s + i for i, g in enumerate("SACL")}, outdoor=TEMP,
                           blocks=BLOCKS, splits={"origins": {"test": [str(STAMPS[o]) for o in ORIGINS]}})


# --- inputs: exactly the 168 h of lagged consumption plus the outdoor temperature over the horizon ---------------

def test_one_step_inputs_are_168_lags_and_the_outdoor_temperature_of_the_target_hour_only():
    s = _series()
    targets = np.array([TEST.start, TEST.start + 5])
    x = mlp_simple_inputs(s, TEMP, targets, "one_step")
    assert x.shape == (2, CONTEXT + 1)
    for row, t in zip(x, targets):
        np.testing.assert_array_equal(row[:CONTEXT], s[t - CONTEXT : t])
        assert row[CONTEXT] == TEMP[t]


def test_day_ahead_inputs_are_168_lags_before_the_origin_and_the_temperature_over_the_24_hours():
    s = _series()
    x = mlp_simple_inputs(s, TEMP, np.array([TEST.start]), "day_ahead")
    assert x.shape == (1, CONTEXT + HORIZON)
    np.testing.assert_array_equal(x[0, :CONTEXT], s[TEST.start - CONTEXT : TEST.start])
    np.testing.assert_array_equal(x[0, CONTEXT:], TEMP[TEST.start : TEST.start + HORIZON])


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        mlp_simple_inputs(_series(), TEMP, np.array([TEST.start]), "weekly")


# --- the windowed multi-output fit -------------------------------------------------------------------------------

def test_trainable_parameter_counts_of_the_two_horizons():
    assert trainable_parameter_count(CONTEXT + 1, 1) == (169 * 16 + 16) + (16 * 16 + 16) + (16 * 1 + 1) == 3009
    assert trainable_parameter_count(CONTEXT + HORIZON, HORIZON) == (192 * 16 + 16) + (16 * 16 + 16) + (16 * 24 + 24) == 3768


def _windows(n_out):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 10))
    y = 3.0 + np.stack([np.tanh(x[:, 0]) * (k + 1) / n_out for k in range(n_out)], axis=1) + 0.02 * rng.normal(size=(300, n_out))
    return x, y, np.arange(0, 200), np.arange(200, 250), np.arange(250, 300)


@pytest.mark.parametrize("n_out", [1, 24])
def test_windowed_fit_gives_one_output_per_step_and_learns(n_out):
    x, y, tr, va, te = _windows(n_out)
    model = fit_mlp_data_only_windows(x[tr], y[tr], x[va], y[va], seed=3, max_epochs=300)
    pred = predict_mlp_data_only_windows(model, x[te])
    assert pred.shape == (len(te), n_out)
    assert model["n_parameters"] == trainable_parameter_count(10, n_out)
    assert np.abs(pred - y[te]).mean() < 0.3 * np.abs(y[te] - y[tr].mean()).mean()


def test_windowed_fit_is_reproducible_normalises_on_training_only_and_starts_from_the_training_mean():
    x, y, tr, va, _ = _windows(1)
    a = fit_mlp_data_only_windows(x[tr], y[tr], x[va], y[va], seed=2, **FAST)
    b = fit_mlp_data_only_windows(x[tr], y[tr], x[va], y[va], seed=2, **FAST)
    np.testing.assert_array_equal(predict_mlp_data_only_windows(a, x[:7]), predict_mlp_data_only_windows(b, x[:7]))
    shifted = fit_mlp_data_only_windows(x[tr], y[tr], x[va] + 100.0, y[va], seed=2, max_epochs=0)
    base = fit_mlp_data_only_windows(x[tr], y[tr], x[va], y[va], seed=2, max_epochs=0)
    np.testing.assert_array_equal(shifted["scaler"][0], base["scaler"][0])  # the validation rows never enter the statistics
    np.testing.assert_allclose(base["scaler"][0], x[tr].mean(axis=0))
    zero = predict_mlp_data_only_windows(base, x[:5])
    assert np.abs(zero - y[tr].mean(axis=0)).max() < 0.5  # an untrained network predicts the training mean


def test_the_scalar_fit_of_e7_is_unchanged():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 12))
    y = 4.0 + 4.0 * np.tanh(x[:, 0])
    model = fit_mlp_data_only(y, x, {"train": slice(0, 400), "validation": slice(400, 500)}, seed=1, max_epochs=5)
    assert set(model) == {"weights", "scaler", "mean", "best_validation_huber"}
    assert model["weights"][-1][0].shape == (16, 1)


# --- the arm through the public forecasting entry points -----------------------------------------------------------

@pytest.mark.parametrize("mode", ["one_step", "day_ahead"])
def test_the_arm_forecasts_every_origin_by_24_hours_and_is_deterministic_in_its_seed(mode):
    s = _series()
    a = fit_predict_mlp_simple(s, TEMP, BLOCKS, ORIGINS, mode, 5, **FAST)
    b = fit_predict_mlp_simple(s, TEMP, BLOCKS, ORIGINS, mode, 5, **FAST)
    assert a.shape == (len(ORIGINS), 24) and np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, fit_predict_mlp_simple(s, TEMP, BLOCKS, ORIGINS, mode, 6, **FAST))


@pytest.mark.parametrize("mode", ["one_step", "day_ahead"])
def test_the_arm_never_reads_the_test_block_or_consumption_after_the_origin(mode):
    s = _series()
    tampered = s.copy()
    tampered[TEST.start + 24 :] += 50.0  # consumption after the first origin's window; the training block is untouched
    first = [ORIGINS[0]]
    a = fit_predict_mlp_simple(s, TEMP, BLOCKS, first, mode, 5, **FAST)
    b = fit_predict_mlp_simple(tampered, TEMP, BLOCKS, first, mode, 5, **FAST)
    np.testing.assert_array_equal(a, b)


def test_the_arm_beats_the_training_mean_on_a_learnable_series():
    s = _series()
    pred = fit_predict_mlp_simple(s, TEMP, BLOCKS, ORIGINS, "day_ahead", 1, max_epochs=300, patience=30)
    truth = np.stack([s[o : o + 24] for o in ORIGINS])
    assert np.sqrt(((pred - truth) ** 2).mean()) < np.sqrt(((s[TRAIN].mean() - truth) ** 2).mean())


def test_baseline_predictions_registers_the_arm_next_to_the_others():
    c = _campaign()
    assert MLP_SIMPLE == "mlp_data_only_simple" and MLP_SIMPLE not in BASELINES  # distinct from E7's arm "mlp_data_only"
    for mode in ("one_step", "day_ahead"):
        out = baseline_predictions(c, MLP_SIMPLE, mode, 7, ORIGINS, mlp_params=FAST)
        assert set(out) == set("SACL") and all(v.shape == (len(ORIGINS), 24) for v in out.values())
    assert not np.array_equal(out["S"], out["A"])  # each group is fitted on its own series


# --- the same Holm family -----------------------------------------------------------------------------------------

def _draws(seed=3):
    rng = np.random.default_rng(seed)
    meas = rng.uniform(5, 15, size=(48, 24))
    arms = {}
    for arm, s in (("physics", 0.1), ("persistence", 2.0), (MLP_SIMPLE, 1.0)):
        arms[arm] = {g: np.stack([meas + rng.normal(0, s, meas.shape) for _ in range(4)]) for g in "SACL"}
    c = SimpleNamespace(groups={g: np.concatenate([np.zeros(100), meas.ravel()]) for g in "SACL"})
    return arms, c, [100 + 24 * i for i in range(48)]


def test_the_arm_lands_in_the_regime_and_group_holm_families():
    arms, c, origins = _draws()
    rows = regime_significance(arms, c, origins, "physics", ["persistence", MLP_SIMPLE], repetitions=100)
    assert len(rows) == 4 and {r["right"] for r in rows} == {"persistence", MLP_SIMPLE}
    expected = holm([r["p_value"] for r in rows])
    np.testing.assert_allclose([r["adjusted_p"] for r in rows], expected)
    group_rows = significance(arms, c, origins, "physics", ["persistence", MLP_SIMPLE], repetitions=100)
    assert len(group_rows) == 8 and {r["right"] for r in group_rows} == {"persistence", MLP_SIMPLE}


# --- E1/E2 for the other arms stays as it was -------------------------------------------------------------------

def _run(mode, baselines, **extra):
    from pi5rc.occupancy import load_calendar  # noqa: F401  (the calendar is a plain mapping below)

    cal = {"opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 6, "end_hour": 18},
           "terms": [{"start": "2024-01-01", "end": "2024-03-10"}], "excluded_periods": [], "holidays": []}
    return run_forecast_experiment(
        _campaign(), cal, mode, seeds=(42,), repetitions=1, schedule="nominal", reference_arms=("seasonal_naive_168",),
        fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 5}, baselines=baselines, bootstrap_repetitions=20, **extra,
    )


@pytest.mark.parametrize("mode", ["one_step", "day_ahead"])
def test_adding_the_arm_leaves_the_other_arms_bit_identical_and_reports_the_parameter_counts(mode):
    plain = _run(mode, ("persistence", "dlinear"), dlinear_params={"epochs": 1})
    with_mlp = _run(mode, ("persistence", "dlinear", MLP_SIMPLE), dlinear_params={"epochs": 1}, mlp_params=FAST)
    assert set(with_mlp["scores"]) == set(plain["scores"]) | {MLP_SIMPLE}
    assert "parameter_counts" not in plain
    for arm, per_group in plain["draws_by_arm"].items():
        for g, values in per_group.items():
            np.testing.assert_array_equal(values, with_mlp["draws_by_arm"][arm][g])
        assert plain["scores"][arm] == with_mlp["scores"][arm]
    assert any(r["right"] == MLP_SIMPLE for r in with_mlp["regime_significance"])
    assert any(r["right"] == MLP_SIMPLE for r in with_mlp["significance"])
    assert all("adjusted_p" in r for r in with_mlp["regime_significance"] if r["p_value"] is not None)
    counts = with_mlp["parameter_counts"]
    assert counts["physics_identified"] == 11
    expected = trainable_parameter_count(CONTEXT + 1, 1) if mode == "one_step" else trainable_parameter_count(CONTEXT + HORIZON, HORIZON)
    assert counts[MLP_SIMPLE] == {g: expected for g in "SACL"}
