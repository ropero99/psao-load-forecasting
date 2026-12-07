"""Benchmark statistics: NRMSE, per-origin differentials, DM-HLN, Holm and the block bootstrap."""

import math

import numpy as np
import pytest

from pi5rc_Benchmark.stats import (
    compare,
    dm_hln,
    holm,
    loss_differential,
    moving_block_interval,
    nrmse,
    origin_squared_error,
)


def test_nrmse_definition():
    meas = np.array([10.0, 10.0, 10.0, 10.0])
    assert abs(nrmse(meas + 1.0, meas) - 10.0) < 1e-12
    assert nrmse(meas, meas) == 0.0
    with pytest.raises(ValueError):
        nrmse(meas, -meas)


def test_per_origin_differential_sign_and_shape():
    meas = np.zeros((5, 24))
    better, worse = meas + 0.1, meas + 1.0
    d = loss_differential(better, worse, meas)
    assert d.shape == (5,) and np.all(d < 0)
    np.testing.assert_allclose(origin_squared_error(worse, meas), 24.0)
    with pytest.raises(ValueError):
        origin_squared_error(better[:, :5], meas)


def test_dm_and_compare_detect_a_clear_difference_and_not_a_null_one():
    rng = np.random.default_rng(0)
    meas = rng.normal(10, 1, (48, 24))
    good = meas + rng.normal(0, 0.1, meas.shape)
    bad = meas + rng.normal(0, 1.0, meas.shape)
    out = compare(good, bad, meas, repetitions=300, seed=1)
    assert out["mean_differential"] < 0 and out["p_value"] < 0.001 and out["interval"][1] < 0
    same = compare(good, good + rng.normal(0, 0.0001, good.shape), meas, repetitions=300, seed=1)
    assert same["p_value"] > 0.05 or same["interval"][0] <= 0 <= same["interval"][1]
    assert dm_hln(np.zeros(10))[0] is None


def test_holm_and_block_bootstrap_helpers():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    with pytest.raises(ValueError):
        holm([1.5])
    lo, hi = moving_block_interval(np.arange(50.0), block=5, repetitions=200, alpha=0.05, seed=1)
    assert lo < 24.5 < hi
    with pytest.raises(ValueError):
        moving_block_interval(np.arange(5.0), block=9, repetitions=10, alpha=0.05, seed=1)


# ---------------------------------------------------------------------------------------------------------------
# Protocol v23 (Exp. E14): lag-1 autocorrelation and the Newey-West sensitivity of the non-inferiority test
# ---------------------------------------------------------------------------------------------------------------

def test_lag1_autocorrelation_matches_the_hand_computed_value():
    from pi5rc_Benchmark.stats import lag1_autocorrelation

    d = [1.0, 3.0, 2.0, 5.0, 4.0]
    # mean 3, centred (-2, 0, -1, 2, 1)
    c = [x - 3.0 for x in d]
    num = sum(c[t] * c[t - 1] for t in range(1, 5))  # (0)(-2) + (-1)(0) + (2)(-1) + (1)(2) = 0
    den = sum(x * x for x in c)  # 4 + 0 + 1 + 4 + 1 = 10
    assert num == 0.0 and den == 10.0
    assert lag1_autocorrelation(d) == 0.0
    # centred (-1.5, -0.5, 0.5, 1.5): lagged products 0.75 - 0.25 + 0.75 = 1.25 over the sum of squares 5
    assert lag1_autocorrelation([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.25 / 5.0)
    assert lag1_autocorrelation([2.0, 2.0, 2.0]) is None  # undefined without variance


def test_newey_west_bandwidth_and_noninferiority_p_match_hand_computed_values():
    from scipy.stats import t

    from pi5rc_Benchmark.stats import newey_west_bandwidth, newey_west_noninferiority

    assert newey_west_bandwidth(48) == 3  # int(4 * 0.48 ** (2/9)) = int(3.39)
    assert newey_west_bandwidth(100) == 4 and newey_west_bandwidth(24) == 2 and newey_west_bandwidth(20) == 2
    d = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.0, 1.5, -0.5, 1.0, 2.5, -1.5, 0.0, 1.0, 0.5, -1.0, 2.0, 1.0, 0.0, 3.0]
    n = len(d)
    lag = newey_west_bandwidth(n)  # 2
    mean = sum(d) / n
    c = [x - mean for x in d]
    gamma = [sum(c[i] * c[i - j] for i in range(j, n)) / n for j in range(lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - j / (lag + 1)) * gamma[j] for j in range(1, lag + 1))
    margin = 2.0
    statistic = (mean - margin) / math.sqrt(lrv / n) * math.sqrt((n - 1) / n)
    out = newey_west_noninferiority(d, margin)
    assert out["bandwidth"] == lag == 2
    assert out["long_run_variance"] == pytest.approx(lrv)
    assert out["statistic_upper"] == pytest.approx(statistic)
    assert out["p_upper"] == pytest.approx(float(t.cdf(statistic, df=n - 1)))
    # with bandwidth 0 it is the declared test of equivalence_dm
    from pi5rc_Benchmark.stats import equivalence_dm

    assert newey_west_noninferiority(d, margin, bandwidth=0)["p_upper"] == pytest.approx(equivalence_dm(d, margin)["p_upper"])
