"""E6 driver: eta selection, verdict rule, band error and an end-to-end smoke run on the toy campaign."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.experiment_e6 import band_error, block_resample, run_e6, select_eta, verdict
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_select_eta_follows_the_v09_criterion():
    nr = {0.0: 10.0, 0.01: 10.5, 0.1: 11.9, 1.0: 12.5}
    band = {0.0: 1.0, 0.01: 0.9, 0.1: 0.5, 1.0: 0.5}
    assert select_eta(nr, band)[0] == 0.1  # lowest admissible band error; the tie between 0.1 and 1.0 is not admissible at 1.0
    nr_all = {**nr, 1.0: 11.0}
    assert select_eta(nr_all, band)[0] == 1.0  # exact ties resolve to the largest eta
    assert select_eta(nr, {0.0: 1.0, 0.01: 0.97, 0.1: 0.96, 1.0: 0.99})[0] == 0.0  # gain below the 0.05 margin
    assert select_eta({0.0: 10.0, 0.01: 12.1, 0.1: 13.0, 1.0: 14.0}, band)[0] == 0.0  # none admissible
    assert select_eta(nr, {0.0: float("nan"), 0.01: 0.9, 0.1: 0.5, 1.0: 0.5})[0] == 0.0  # eta = 0 unscored


def test_the_validation_block_uses_the_336_hour_welch_segments():
    from pi5rc_Benchmark.band_metric import band_error as corrected

    t = np.arange(576)
    x = 5 + np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 12)
    out = corrected(x, x, length=336, hop=168)
    assert out["summary"] == 0.0 and 24 in out["used_periods"]


def test_verdict_never_exceeds_partially_supported():
    assert verdict([-0.2, -0.01], True, True) == "partially supported"
    assert verdict([-0.2, 0.01], True, True) == "not supported"
    assert verdict([-0.2, -0.01], False, True) == "not supported"
    assert verdict([-0.2, -0.01], True, False) == "inconclusive"


def test_band_error_is_zero_for_identical_series_and_block_resample_is_in_range():
    x = np.sin(np.arange(1152) * 2 * np.pi / 24) + 2.0
    assert band_error(x, x) == 0.0
    assert band_error(2 * x, x) > 0.5
    idx = block_resample(1152, np.random.default_rng(0))
    assert idx.size == 1152 and idx.min() >= 0 and idx.max() < 1152


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e6_runs_end_to_end_on_the_toy_campaign():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    record = run_e6(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=1,
                    fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 40}, bootstrap_repetitions=40)
    assert record["verdict"] in {"partially supported", "not supported", "inconclusive"}
    assert set(record["selected_eta"]) == {"S", "A", "C", "L"}
    assert np.isfinite(record["H6a"]["difference"]) and np.isfinite(record["H6b"]["difference_pp"])
    assert record["draws_by_arm"]["eta"]["S"].shape == (1, 48, 24)


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_e6_gives_the_same_arms_with_two_workers():
    campaign, _truth = make_toy_campaign(DATASETS, CALENDAR)
    kwargs = {"seeds": (42, 1337), "repetitions": 1, "fit_kwargs": {"mu_grid": (1e-3,), "max_nfev": 30}, "bootstrap_repetitions": 30}
    a = run_e6(campaign, load_calendar(CALENDAR), **kwargs)
    b = run_e6(campaign, load_calendar(CALENDAR), workers=2, **kwargs)
    for arm in ("eta", "eta_zero"):
        for g in "SACL":
            np.testing.assert_array_equal(a["draws_by_arm"][arm][g], b["draws_by_arm"][arm][g])
    assert a["selected_eta"] == b["selected_eta"] and a["verdict"] == b["verdict"]


def test_noninferiority_dm_reads_the_two_point_margin():
    from pi5rc_Benchmark.experiment_e6 import noninferiority_dm

    rng = np.random.default_rng(0)
    meas = rng.uniform(5, 15, size=(4, 48, 24))[0][None].repeat(4, axis=0)[:1]  # (1, origins, hours) shape helper
    meas = meas[0]
    base = {g: np.stack([meas + rng.normal(0, 1.0, meas.shape) for _ in range(3)]) for g in "SACL"}
    close = {g: np.stack([meas + rng.normal(0, 1.02, meas.shape) for _ in range(3)]) for g in "SACL"}  # tiny loss
    far = {g: np.stack([meas + rng.normal(0, 3.0, meas.shape) for _ in range(3)]) for g in "SACL"}
    m = {g: meas for g in "SACL"}
    ok, bad = noninferiority_dm(close, base, m, margin_pp=2.0), noninferiority_dm(far, base, m, margin_pp=2.0)
    assert ok["p_value"] < 0.05 < bad["p_value"] and ok["origins"] == 48
