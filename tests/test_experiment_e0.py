"""E0 (gate G0, protocol v09): the verdict per group on the validation block."""

from types import SimpleNamespace

import numpy as np

from pi5rc_Benchmark.experiment_e0 import GATE_GROUPS, THRESHOLD_PP, gate_passed, run_e0

WEEKS = 12
N = 24 * 7 * WEEKS
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)
TRAIN = slice(0, 24 * 7 * 8)
VAL = slice(24 * 7 * 8, 24 * 7 * 10)
HOURS = STAMPS.astype(np.int64) % 24
TEMP = 22 + 6 * np.sin(np.arange(N) / 23.0) + np.random.default_rng(1).normal(0, 0.5, N)
ORIGINS = [str(STAMPS[i]).replace("T", " ") + ":00" for i in range(VAL.start, VAL.stop, 24)]


def _campaign(groups):
    return SimpleNamespace(
        timestamps=STAMPS, groups=groups, outdoor=TEMP,
        blocks={"train": TRAIN, "validation": VAL, "test": slice(VAL.stop, N)},
        splits={"origins": {"validation": ORIGINS}},
    )


def _groups():
    profile = 40.0 + 3 * np.sin(2 * np.pi * HOURS / 24)
    rng = np.random.default_rng(2)
    return {
        "S": profile + 4.0 * (TEMP - 22) + rng.normal(0, 0.3, N),  # temperature signal
        "L": profile + rng.normal(0, 1.5, N),  # profile only
        "A": profile + 4.0 * (TEMP - 22) + rng.normal(0, 0.3, N),
        "C": np.full(N, np.nan),  # cannot be fitted
    }


def test_gate_verdicts_per_group():
    res = run_e0(_campaign(_groups()))
    assert THRESHOLD_PP == 1.0 and GATE_GROUPS == ("S", "L")
    assert res["S"]["verdict"] == "gate passed" and res["S"]["difference_pp"] >= 1.0
    assert res["L"]["verdict"] == "gate failed" and res["L"]["difference_pp"] < 1.0
    assert res["A"]["verdict"] == "descriptive" and res["A"]["difference_pp"] >= 1.0
    assert res["C"]["verdict"] == "inconclusive"


def test_secondary_measures_are_reported_for_both_regressions():
    row = run_e0(_campaign(_groups()))["S"]
    for key in ("nrmse_profile", "nrmse_temperature", "mae_profile", "mae_temperature", "rmse_profile", "rmse_temperature"):
        assert np.isfinite(row[key])
    assert np.isclose(row["difference_pp"], row["nrmse_profile"] - row["nrmse_temperature"])


def test_gate_flag_read_by_other_experiments():
    res = run_e0(_campaign(_groups()))
    assert gate_passed(res, "S") is True and gate_passed(res, "L") is False
    assert gate_passed(res, "A") is None and gate_passed(res, "C") is None
