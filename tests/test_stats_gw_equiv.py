"""Known-answer tests of the Giacomini-White and equivalence statistics (toy gate v11, S7, S8)."""

import numpy as np
import pytest

from pi5rc_Benchmark.stats import dm_hln, equivalence_dm, gw_test, holm


def noise(n=400, seed=0, scale=1.0):
    return np.random.default_rng(seed).normal(0, scale, n)


def test_existing_outputs_unchanged_on_fixed_input():
    d = np.array([0.5, -0.2, 0.9, 0.1, -0.4, 0.7, 0.3, -0.1, 0.6, 0.2])
    statistic, p = dm_hln(d, 1)
    assert statistic == pytest.approx(1.9598237397554634, rel=1e-12)
    assert p == pytest.approx(0.08166753837942112, rel=1e-12)
    statistic3, p3 = dm_hln(d, 3)
    assert (statistic3, p3) == (pytest.approx(4.368139782709604, rel=1e-12), pytest.approx(0.0018019649781952278, rel=1e-12))
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_gw_identical_series_is_undefined():
    out = gw_test(np.zeros(50))
    assert out["statistic"] is None and out["p_value"] is None and out["effect_size"] is None


def test_gw_clear_shift_rejects_and_matches_dm_square():
    d = noise() + 0.5
    out = gw_test(d)
    assert out["p_value"] < 1e-6 and out["statistic"] > 0 and out["df"] == 1
    assert out["effect_size"] == pytest.approx(d.mean() / d.std(ddof=1), rel=1e-6)
    # constant instrument: Wald statistic is n * mean^2 / lrv, i.e. the plain DM statistic squared before HLN
    n = len(d)
    assert out["statistic"] == pytest.approx(n * d.mean() ** 2 / np.mean(d ** 2), rel=1e-9)


def test_gw_null_does_not_reject_and_sign_symmetric():
    d = noise(seed=3)
    assert gw_test(d)["p_value"] > 0.05
    assert gw_test(d)["statistic"] == pytest.approx(gw_test(-d)["statistic"])


def test_gw_nested_degenerate_tiny_differential_is_still_defined():
    # nested model whose extra term is almost zero: loss differential is tiny but not identically zero
    d = 1e-9 * noise(seed=5) + 1e-9
    out = gw_test(d)
    assert out["statistic"] is not None and out["p_value"] < 0.01


def test_gw_lag_instrument_detects_predictable_sign():
    rng = np.random.default_rng(7)
    d = np.empty(600)
    d[0] = 0.0
    for i in range(1, 600):  # zero unconditional mean but conditionally predictable by d_{t-1}
        d[i] = 0.8 * d[i - 1] + rng.normal(0, 1)
    cond = gw_test(d, instrument="lag")
    assert cond["df"] == 2 and cond["p_value"] < 1e-6
    assert gw_test(d)["p_value"] > cond["p_value"]


def test_gw_window_label_and_validation():
    assert gw_test(noise(), window="rolling")["window"] == "rolling"
    assert gw_test(noise())["window"] == "fixed"
    with pytest.raises(ValueError):
        gw_test(noise(), window="expanding")
    with pytest.raises(ValueError):
        gw_test(noise(), instrument="bogus")
    with pytest.raises(ValueError):
        gw_test([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        gw_test(noise(), horizon=0)


def test_equiv_margin_larger_than_true_difference_is_equivalent():
    d = noise(seed=1) * 0.5 + 0.05
    out = equivalence_dm(d, margin=0.5)
    assert out["equivalent"] is True and out["p_value"] < 0.05
    assert out["p_value"] == max(out["p_lower"], out["p_upper"])
    assert out["statistic_lower"] > 0 > out["statistic_upper"]


def test_equiv_margin_smaller_than_true_difference_is_not_equivalent():
    d = noise(seed=1) * 0.5 + 0.5
    out = equivalence_dm(d, margin=0.1)
    assert out["equivalent"] is False and out["p_value"] > 0.95
    assert out["mean_differential"] == pytest.approx(d.mean())


def test_equiv_two_sided_and_effect_size():
    d = noise(seed=2) * 0.5 - 0.5
    out = equivalence_dm(d, margin=0.1)
    assert out["equivalent"] is False and out["p_lower"] > 0.95 and out["p_upper"] < 0.05
    assert out["effect_size"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert out["margin"] == 0.1 and out["origins"] == len(d)


def test_equiv_identical_series_is_undefined_and_margin_validated():
    out = equivalence_dm(np.zeros(30), margin=0.1)
    assert out["p_value"] is None and out["equivalent"] is None
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            equivalence_dm(noise(), margin=bad)
