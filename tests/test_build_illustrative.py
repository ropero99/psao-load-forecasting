"""The illustrative records pick their examples by a declared rule and reproduce the runs they read."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "pi5rc" / "Results"


def _module():
    spec = importlib.util.spec_from_file_location("build_illustrative", REPO / "scripts" / "build_illustrative.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build():
    return _module()


def _record(path):
    return json.loads((RESULTS / path).read_text())


# ------------------------------------------------------------------------------------------- the pure helpers

def test_lower_median_key_takes_the_lower_middle_and_breaks_ties_by_key(build):
    assert build.lower_median_key({"a": 3.0, "b": 1.0, "c": 2.0}) == "c"
    assert build.lower_median_key({"a": 4.0, "b": 1.0, "c": 2.0, "d": 3.0}) == "c"  # lower of the two middles
    assert build.lower_median_key({"b": 1.0, "a": 1.0}) == "a"
    with pytest.raises(ValueError):
        build.lower_median_key({})


def test_closest_key_takes_the_nearest_value(build):
    assert build.closest_key({"S": 17.2, "L": 18.8, "A": 68.7, "C": 78.8}, 31.4) == "L"
    assert build.closest_key({"x": 1.0, "y": 3.0}, 2.0) == "x"  # a tie goes to the first key


def test_weeks_are_seven_consecutive_daily_origins(build):
    origins = [0, 24, 48, 72, 96, 120, 144, 168, 240, 264]
    assert build.week_starts(origins) == [0, 1]
    assert build.week_starts(origins[:6]) == []


def test_median_week_is_the_lower_median_of_the_weekly_nrmse(build):
    meas = np.full((9, 24), 10.0)
    pred = meas.copy()
    pred[:, :] += np.arange(9)[:, None]  # day i is off by i: later weeks score worse
    start, score = build.median_week(pred, meas, np.arange(9) * 24)
    assert start == 1  # three weeks (starts 0, 1, 2): the median one
    assert score == pytest.approx(build.nrmse(pred[1:8], meas[1:8]))
    with pytest.raises(ValueError):
        build.median_week(pred[:3], meas[:3], np.arange(3) * 24)


def test_empirical_band_is_the_per_lead_residual_quantile(build):
    rng = np.random.default_rng(0)
    meas = rng.normal(size=(200, 24))
    pred = np.zeros((200, 24))
    low, high = build.empirical_band(pred, meas, (0.05, 0.95))
    assert low.shape == high.shape == (24,)
    assert np.all(low < 0) and np.all(high > 0)
    assert low[3] == pytest.approx(np.quantile(meas[:, 3], 0.05))


def test_profile_interval_keeps_the_converged_points_within_the_cut(build):
    taus = [1.0, 2.0, 4.0, 8.0, 16.0]
    loglik = [-10.0, -1.0, 0.0, -1.5, -3.0]
    assert build.profile_interval(taus, loglik, 3.841) == (2.0, 8.0)
    assert build.profile_interval(taus, loglik, 3.841, [True, False, True, True, True]) == (4.0, 8.0)
    assert build.profile_interval(taus, [float("nan")] * 5, 3.841) is None


def test_check_refuses_a_number_that_is_not_reproduced(build):
    assert build.check("x", 1.0, 1.0 + 1e-12)["recomputed"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        build.check("x", 1.0, 1.001)


# ------------------------------------------------------------------------------------------ the stored records

def test_the_examples_follow_the_declared_rule(build):
    chosen = build.choose_units(_record("full-v22/e12.json"), _record("full-v23/e14.json"))
    for name in ("representation", "profile", "forecasts"):
        assert _record(f"illustrative/{name}.json")["selection"] == json.loads(json.dumps(chosen))
    assert chosen["campus"]["unit"] == "L"


def test_every_record_carries_its_reproduced_checks():
    for name in ("representation", "profile", "forecasts"):
        alignment = _record(f"illustrative/{name}.json")["alignment"]
        assert alignment
        for entry in alignment:
            gap = abs(entry["recorded"] - entry["recomputed"])
            assert gap <= entry["tolerance"] * max(1.0, abs(entry["recorded"])), entry["check"]


def test_the_additive_parts_add_up_to_the_plotted_psao_forecast():
    representation = _record("illustrative/representation.json")
    forecasts = _record("illustrative/forecasts.json")
    for parts, example in zip(representation["decomposition"], forecasts["examples"]):
        assert parts["unit"] == example["unit"]
        total = np.sum([np.asarray(v, dtype=float) for v in parts["parts"].values()], axis=0)
        np.testing.assert_allclose(total, np.asarray(example["predictions"]["PSAO"], dtype=float), rtol=0, atol=1e-9)
        assert len(total) == 168


def test_the_forecast_week_and_band_are_well_formed():
    for example in _record("illustrative/forecasts.json")["examples"]:
        assert len(example["input"]) == len(example["input_hours"]) == 168
        assert np.all(np.diff(example["origins"]) == 24) and len(example["origins"]) == 7
        assert set(example["predictions"]) == {"PSAO", "Seasonal Kalman grey-box", "SARIMAX", "Tuned LightGBM"}
        low, high = (np.asarray(example["band"][k], dtype=float) for k in ("low", "high"))
        assert np.all(low <= high)
        assert example["band"]["quantiles"] == [0.05, 0.95]


def test_the_coherence_and_profile_read_the_recorded_runs():
    e9 = _record("full-v18/e9.json")
    e12 = _record("full-v22/e12.json")
    coherence = _record("illustrative/representation.json")["coherence"]
    campus = next(g for g in e9["C"]["groups"] if g["group"] == "L")
    assert coherence[2]["mean"] == pytest.approx(campus["frequency"]["coherence"], abs=1e-12)
    assert coherence[2]["threshold"] == campus["threshold"]
    selected = [v for v in coherence[2]["coherence"] if v is not None]
    assert np.mean(selected) == pytest.approx(coherence[2]["mean"], abs=1e-12)
    for row in _record("illustrative/profile.json")["rows"]:
        fit = e12["levels"][row["level"]]["fits"][row["unit"]]
        assert row["interval"] == pytest.approx(fit["profile_interval"], abs=1e-12)
        assert max(v for v in row["relative_loglik"] if v is not None) == 0.0
    toy = _record("illustrative/profile.json")["rows"][0]
    assert toy["interval"][0] <= toy["truth_tau"] <= toy["interval"][1]
