"""Toy variants T1 (negative controls) and T2 (model mismatch): T0 untouched, switches visible in truth."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
pytestmark = pytest.mark.skipif(
    not CALENDAR.exists() or not (DATASETS / "ee-ia-consumo-circuitos/consumo-circuitos.csv").exists(),
    reason="the measured campaign or its calendar is not present",
)

# sha256 of the float64 bytes of each group of the T0 world at the default seed, taken before `variant` existed.
T0_GOLDEN = {
    "S": "7f479b06b6f61a1db51b1ee0102fb960a036efc8ced973fa664c3dca7882ca90",
    "A": "9bd815783e16ee51a9e97d8663fa3497069c8271363b80ea0df2b17c5f9763fb",
    "C": "b88ac9230126d9a4c34b62b62f5ededbe58549f57629cd6a2f827a876f88ee7b",
    "L": "6745eeab6467f9c51cb57fa2ca7c9d795e9c0a9463814462c148b3c2a217bff2",
}
# sha256 of each group of T0b, the planted world that `variant=None` / "T0" built before T0 was split in T0a and T0b.
T0B_GOLDEN = {
    "S": "e44e9c6805616f2de432821e5f199d615f40dbaebe061bb8ac9fe4ace84f7bc8",
    "A": "86432ee70894a6ac995185c084db33d404b76a9fe6857ee00be623170644208e",
    "C": "8534f174202ebb80744dc371a1c3ac7773f6205150be12c309f6ce74d71b02d3",
    "L": "994860074236e8f603d32e3f2d560628ba37b2afa19f946b686c2fe86ff4a117",
}
# sha256 of each group of the moderate T2 at the default seed (constants 0.15, 0.125, 15 min), pinned when the split was made.
T2_GOLDEN = {
    "S": "54cc61fb7c5206700182fd46e547ba72e1b5383581be5fda54fb9bff5b7332d1",
    "A": "1895284fc39672fa710ba04f98fff3dfdd7ca9a1235d563c99bd68f1a6cdf3ef",
    "C": "724b48777abe4da130a85cab7852fb70cc56eff31dc6793886141e92fa8c4d03",
    "L": "738f6d0c6b65a1b4bb337312229b658ceb3a3eacc1a551502a78d1479600f91c",
}
NEGATIVE_CONTROLS = ("T1_no_temperature", "T1_no_spectral", "T1_no_residual")
GROUPS = ("S", "A", "C", "L")
BASED_ON_T0A = ("T1_no_temperature", "T2", "T2_strong")

# sha256 of each group of T2_strong at the default seed = the bytes the T2 variant built before it was split in moderate and strong.
T2_STRONG_GOLDEN = {
    "S": "85b4b90e9ff23400248e7b0deaa503b52d7628dc45834eff8cd567374b606778",
    "A": "50d23009d199ff66bf555863ba0fa66264791c35a5dc316cbc1edebfa1b52fe1",
    "C": "688adf3b6c4bf2b99c85e3d0c1e6255e8406542ca5ac4e9dbdd1e4c971514d67",
    "L": "3163c27dd604491b95f050ec56241e04ca8d57c36aa4bb034376ed59c6419100",
}


@pytest.fixture(scope="module")
def worlds():
    cache = {}

    def get(variant=None, seed=20261001):
        key = (variant, seed)
        if key not in cache:
            kwargs = {} if variant is None else {"variant": variant}
            cache[key] = make_toy_campaign(DATASETS, CALENDAR, seed=seed, **kwargs)
        return cache[key]

    return get


def test_t0_base_is_bit_identical_to_the_previous_default_world(worlds):
    campaign, truth = worlds("T0_base")
    for g, digest in T0_GOLDEN.items():
        assert hashlib.sha256(campaign.groups[g].tobytes()).hexdigest() == digest
    assert set(truth) == {"parameters", "occupancy", "auxiliary"}


def test_t0a_is_the_clean_world_bit_identical_to_t0_base_and_the_former_default_t0(worlds):
    a, truth_a = worlds("T0a")
    base, truth_base = worlds("T0_base")
    for g, digest in T0_GOLDEN.items():
        assert hashlib.sha256(a.groups[g].tobytes()).hexdigest() == digest
        np.testing.assert_array_equal(a.groups[g], base.groups[g])
    assert set(truth_a) == set(truth_base) == {"parameters", "occupancy", "auxiliary"}


def test_t0b_is_the_former_planted_default_and_t0_names_it(worlds):
    b, truth_b = worlds("T0b")
    default, _ = worlds(None)
    named, _ = worlds("T0")
    for g, digest in T0B_GOLDEN.items():
        assert hashlib.sha256(b.groups[g].tobytes()).hexdigest() == digest
        np.testing.assert_array_equal(default.groups[g], b.groups[g])
        np.testing.assert_array_equal(named.groups[g], b.groups[g])
    assert truth_b["variant"] == "T0b" and list(truth_b["switched_off"]) == []
    for key in ("clean_energy", "physics_energy", "planted_residual", "planted_spectral"):
        assert np.any(truth_b[key]["C"] != 0)


def test_default_t0_plants_the_mechanisms_and_keeps_the_base_parameters(worlds):
    default, truth = worlds(None)
    explicit, _ = worlds("T0")
    base, base_truth = worlds("T0_base")
    for g in GROUPS:
        np.testing.assert_array_equal(default.groups[g], explicit.groups[g])
        assert hashlib.sha256(default.groups[g].tobytes()).hexdigest() != T0_GOLDEN[g]
        np.testing.assert_array_equal(truth["parameters"][g], base_truth["parameters"][g])  # same tau 5/6/4/7 h
        # the planted parts have zero mean over the series, so the group totals stay comparable to the base world
        assert abs(default.groups[g].mean() / base.groups[g].mean() - 1) < 0.02
    assert truth["variant"] == "T0" and list(truth["switched_off"]) == []
    for key in ("clean_energy", "physics_energy", "planted_residual", "planted_spectral"):
        assert set(truth[key]) == set(GROUPS)
        assert np.any(truth[key]["C"] != 0)
    again, _ = make_toy_campaign(DATASETS, CALENDAR)
    other, _ = make_toy_campaign(DATASETS, CALENDAR, seed=7)
    for g in GROUPS:
        np.testing.assert_array_equal(default.groups[g], again.groups[g])  # determinism by seed
    assert not np.allclose(default.groups["C"], other.groups["C"])


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        make_toy_campaign(DATASETS, CALENDAR, variant="T9")


@pytest.mark.parametrize("variant", NEGATIVE_CONTROLS + ("T2", "T2_strong"))
def test_variant_shape_truth_and_reproducibility(worlds, variant):
    campaign, truth = worlds(variant)
    t0, t0_truth = worlds("T0a" if variant in BASED_ON_T0A else "T0b")
    assert tuple(campaign.groups) == ("S", "A", "C", "L")
    assert all(v.shape == (6552,) and np.all(v >= 0) and np.all(np.isfinite(v)) for v in campaign.groups.values())
    assert truth["variant"] == variant
    assert isinstance(truth["switched_off"], (list, tuple)) and len(truth["switched_off"]) >= 1
    for key in ("parameters", "occupancy", "auxiliary"):
        assert key in truth
    for g in ("S", "A", "C", "L"):
        np.testing.assert_array_equal(truth["parameters"][g], t0_truth["parameters"][g])
        assert not np.array_equal(campaign.groups[g], t0.groups[g])
    np.testing.assert_array_equal(campaign.outdoor, t0.outdoor)
    again, _ = make_toy_campaign(DATASETS, CALENDAR, variant=variant)
    for g in campaign.groups:
        np.testing.assert_array_equal(campaign.groups[g], again.groups[g])
    other, _ = make_toy_campaign(DATASETS, CALENDAR, variant=variant, seed=7)
    assert not np.allclose(campaign.groups["C"], other.groups["C"])


def _hourly_corr(campaign, g):
    return abs(np.corrcoef(campaign.groups[g], campaign.outdoor)[0, 1])


def test_no_temperature_removes_the_dependence_on_outdoor_temperature(worlds):
    t0, _ = worlds("T0a")
    t1, truth = worlds("T1_no_temperature")
    assert "temperature" in " ".join(truth["switched_off"])
    for g in ("S", "L"):  # always conditioned: the temperature drives them directly
        assert _hourly_corr(t0, g) > 0.9
        assert _hourly_corr(t1, g) < 0.1
    assert not any(np.any(truth[k][g]) for k in ("planted_residual", "planted_spectral") for g in GROUPS)  # built on T0a: nothing planted


def _band_power(x):
    f = np.fft.rfftfreq(len(x))
    return np.sum(np.abs(np.fft.rfft(x - x.mean())) ** 2 * ((f > 1 / 30) & (f < 1 / 5)))


def test_no_spectral_removes_exactly_the_planted_spectral_component_of_t0b(worlds):
    b, tb = worlds("T0b")
    c, tc = worlds("T1_no_spectral")
    assert "spectral" in " ".join(tc["switched_off"])
    for g in GROUPS:
        # the difference between base and control energy is exactly the removed component (b), nothing else
        np.testing.assert_allclose(b.groups[g] - c.groups[g], tb["planted_spectral"][g], atol=1e-9)
        assert np.any(tb["planted_spectral"][g] != 0) and not np.any(tc["planted_spectral"][g])
        np.testing.assert_array_equal(tc["planted_residual"][g], tb["planted_residual"][g])  # (a) is kept
        np.testing.assert_array_equal(tc["physics_energy"][g], tb["physics_energy"][g])
        np.testing.assert_allclose(tc["clean_energy"][g], tb["clean_energy"][g] - tb["planted_spectral"][g], atol=1e-12)


def test_no_spectral_keeps_the_residual_harmonics_and_loses_only_the_planted_band_energy(worlds):
    from pi5rc_Benchmark.band_metric import band_error

    b, tb = worlds("T0b")
    c, tc = worlds("T1_no_spectral")
    test = b.blocks["test"]
    for g in ("S", "L"):
        assert {24, 12} <= set(band_error(c.groups[g][test], c.groups[g][test])["used_periods"]), g
        assert 168 in band_error(b.groups[g][test], b.groups[g][test])["used_periods"], g


def test_no_residual_removes_exactly_the_planted_residual_of_t0b_and_keeps_every_other_draw(worlds):
    b, tb = worlds("T0b")
    c, tc = worlds("T1_no_residual")
    assert "residual" in " ".join(tc["switched_off"])
    for g in GROUPS:
        np.testing.assert_allclose(b.groups[g] - c.groups[g], tb["planted_residual"][g], atol=1e-9)
        assert np.any(tb["planted_residual"][g] != 0) and not np.any(tc["planted_residual"][g])
        np.testing.assert_array_equal(tc["planted_spectral"][g], tb["planted_spectral"][g])  # (b) is kept
        np.testing.assert_array_equal(tc["physics_energy"][g], tb["physics_energy"][g])
        np.testing.assert_allclose(tc["clean_energy"][g], tb["clean_energy"][g] - tb["planted_residual"][g], atol=1e-12)
        # T0b's exact noise form and stream: the noise realisation (data minus its clean signal) is the same
        np.testing.assert_allclose(c.groups[g] - tc["clean_energy"][g], b.groups[g] - tb["clean_energy"][g], atol=1e-9)


def test_no_temperature_is_built_on_t0a_with_nothing_planted(worlds):
    _, ta = worlds("T0a")
    _, tc = worlds("T1_no_temperature")
    for g in GROUPS:
        assert not np.any(tc["planted_residual"][g]) and not np.any(tc["planted_spectral"][g])
        np.testing.assert_allclose(tc["clean_energy"][g], tc["physics_energy"][g], atol=1e-12)
        np.testing.assert_array_equal(tc["occupancy"][g], ta["occupancy"][g])


def test_t2_records_the_mismatch_and_differs_from_the_fitted_structure(worlds):
    _t2, truth = worlds("T2")
    joined = " ".join(truth["switched_off"])
    assert "two thermal masses" in joined and "occupancy noise" in joined and "shifted schedule" in joined
    assert truth["mismatch"]["schedule_shift_minutes"] != 0
    # the occupancy the fitted model will see is the nominal one; the one that generated the data is separate
    t0_occ = worlds("T0a")[1]["occupancy"]
    for g in ("A", "C"):
        np.testing.assert_array_equal(truth["occupancy"][g], t0_occ[g])
        assert not np.array_equal(truth["actual_occupancy"][g], t0_occ[g])


def test_t2_is_built_on_t0a_with_no_planted_parts(worlds):
    _t2, truth = worlds("T2")
    for g in GROUPS:
        assert not np.any(truth["planted_residual"][g]) and not np.any(truth["planted_spectral"][g])
        np.testing.assert_allclose(truth["clean_energy"][g], truth["physics_energy"][g], atol=1e-12)


def test_the_matched_world_of_the_mismatch_gap_is_t0a():
    from pi5rc_Benchmark.toy_variants import matched_pair

    (c0, _), (c2, t2) = matched_pair(DATASETS, CALENDAR, 20261001)
    for g, digest in T0_GOLDEN.items():
        assert hashlib.sha256(c0.groups[g].tobytes()).hexdigest() == digest
    assert t2["variant"] == "T2"


def test_mismatch_gap_is_nrmse_under_mismatch_minus_matched_t0_same_groups_and_seeds():
    from pi5rc_Benchmark.toy_variants import mismatch_gap

    calls = []

    def fake_nrmse(campaign, truth, group, seed):
        calls.append((truth.get("variant", "T0"), group, seed))
        return (10.0 if truth.get("variant") == "T2" else 4.0) + seed

    gap = mismatch_gap(DATASETS, CALENDAR, groups=("A", "C"), seeds=(1, 2), nrmse_fn=fake_nrmse)
    assert gap["per_group_seed"] == {("A", 1): 6.0, ("A", 2): 6.0, ("C", 1): 6.0, ("C", 2): 6.0}
    assert gap["per_group"] == {"A": 6.0, "C": 6.0}
    assert gap["mean"] == 6.0
    assert sorted(calls) == sorted(
        [(v, g, s) for v in ("T0", "T2") for g in ("A", "C") for s in (1, 2)]
    )


def _hour_of_day_corrector_gain(campaign, truth, g):
    """Best over three seeds of the validation NRMSE of the exact physics minus that of physics plus a small
    bounded corrector (the production one) that reads the exogenous inputs with no physics column: o_k, hour
    and weekday encodings and the outdoor temperature (early stopping makes a single seed unreliable)."""
    from pi5rc.corrector import fit_group_corrector
    from pi5rc.corrector_ref import build_features

    n = campaign.groups[g].size
    zeros = {"energy": np.zeros(n), "state": np.zeros(n + 1), "load": np.zeros(n)}
    x = build_features(campaign.timestamps, campaign.outdoor, truth["occupancy"][g], zeros)
    gains = []
    for seed in (0, 1, 2):
        r = fit_group_corrector(truth["physics_energy"][g], campaign.groups[g], x, campaign.blocks, seed=seed)
        gains.append(r["nrmse_physics_validation"] - r["nrmse_hybrid_validation"])
    return max(gains)


# the bound s = 0.25 x mean training energy caps what can be learned: S and L clear the 1 pp gate by a margin,
# A and C (mean dominated by off hours, noise larger than the planted part) only show a gain over their controls
MIN_GAIN_PP = {"S": 2.0, "L": 1.0, "A": 0.3, "C": 0.1}


@pytest.mark.parametrize("group", GROUPS)
def test_planted_residual_is_learnable_in_t0_and_absent_in_the_controls(worlds, group):
    gain = {v: _hour_of_day_corrector_gain(*worlds(v), group) for v in ("T0b", "T1_no_residual")}
    assert gain["T0b"] > MIN_GAIN_PP[group], gain
    assert gain["T1_no_residual"] < 0.3, gain


def test_planted_residual_is_periodic_in_the_hour_of_the_day_and_inside_the_corrector_bound(worlds):
    from pi5rc.corrector_ref import BETA

    campaign, truth = worlds("T0b")
    train = campaign.blocks["train"]
    hours = (campaign.timestamps.astype("datetime64[h]") - campaign.timestamps.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    for g in GROUPS:
        r = truth["planted_residual"][g]
        bound = BETA * campaign.groups[g][train].mean()
        assert 0.1 * bound < np.abs(r).max() < 0.8 * bound  # present and well inside the bound s
        on = r != 0
        profile = np.array([r[on & (hours == h)].mean() for h in range(24)])
        for h in range(24):  # the same value at the same hour of the day on every conditioned hour
            if np.any(on & (hours == h)):
                np.testing.assert_allclose(r[on & (hours == h)], profile[h], atol=1e-12)
        profile = np.nan_to_num(profile)
        harmonics = np.abs(np.fft.rfft(profile - profile.mean()))
        assert harmonics[2:].max() > 0.15 * harmonics[1]  # a shape with harmonics, not a pure sinusoid


def test_spectral_content_lifts_the_measured_bands_over_the_noise_floor_in_t0b(worlds):
    from pi5rc_Benchmark.band_metric import band_error

    t0, truth = worlds("T0b")
    base, _ = worlds("T0a")
    test = t0.blocks["test"]
    for g in GROUPS:
        x = t0.groups[g][test]
        assert {168, 24, 12} <= set(band_error(x, x)["used_periods"]), g
        physics = truth["physics_energy"][g][test]
        assert band_error(physics, base.groups[g][test])["summary"] < 0.1, g  # the base world: reproduced
    for g in ("S", "L"):
        # the physics (here the exact one) reproduces the planted bands only partly where it is driven by the
        # temperature; in A and C the schedule's own band power dominates and the planted part is below it
        assert band_error(truth["physics_energy"][g][test], t0.groups[g][test])["summary"] > 0.2, g


def test_no_temperature_and_t2_share_the_truth_parameters_and_noise_form_of_t0a(worlds):
    _, tt = worlds("T1_no_temperature")
    _, t2 = worlds("T2")
    _, ta = worlds("T0a")
    for g in GROUPS:
        np.testing.assert_array_equal(tt["parameters"][g], ta["parameters"][g])
        np.testing.assert_array_equal(t2["parameters"][g], ta["parameters"][g])


# --- T2 severities (toy gate S15): T2 moderate (half) and T2_strong (the former constants) -----------------------------

def test_t2_constants_are_named_documented_and_moderate_is_half_of_strong():
    from pi5rc_Benchmark import toy_variants as tv

    assert (tv.FAST_CAPACITY_SHARE, tv.OCCUPANCY_NOISE, tv.SHIFT_MINUTES) == (0.15, 0.125, 15)
    assert (tv.FAST_CAPACITY_SHARE_STRONG, tv.OCCUPANCY_NOISE_STRONG, tv.SHIFT_MINUTES_STRONG) == (0.3, 0.25, 30)
    assert "T2_strong" in tv.VARIANTS and "T2" in tv.VARIANTS
    for name in ("FAST_CAPACITY_SHARE", "OCCUPANCY_NOISE", "SHIFT_MINUTES"):
        assert getattr(tv, name) * 2 == getattr(tv, name + "_STRONG")
    assert "T2_strong" in tv.__doc__ and "moderate" in tv.__doc__


def test_t2_strong_keeps_the_bytes_the_former_t2_built(worlds):
    campaign, _ = worlds("T2_strong")
    for g, digest in T2_STRONG_GOLDEN.items():
        assert hashlib.sha256(campaign.groups[g].tobytes()).hexdigest() == digest


def test_t2_moderate_differs_from_t2_strong_in_bytes_and_records_its_own_constants(worlds):
    moderate, mt = worlds("T2")
    strong, st = worlds("T2_strong")
    for g in GROUPS:
        assert not np.array_equal(moderate.groups[g], strong.groups[g])
        assert hashlib.sha256(moderate.groups[g].tobytes()).hexdigest() == T2_GOLDEN[g] != T2_STRONG_GOLDEN[g]
    assert mt["mismatch"] == {"schedule_shift_minutes": 15, "occupancy_noise_sd": 0.125, "thermal_masses": 2, "fast_capacity_share": 0.15}
    assert st["mismatch"] == {"schedule_shift_minutes": 30, "occupancy_noise_sd": 0.25, "thermal_masses": 2, "fast_capacity_share": 0.3}
    assert mt["variant"] == "T2" and st["variant"] == "T2_strong"


def test_t2_moderate_is_closer_to_t0a_than_t2_strong(worlds):
    t0a, _ = worlds("T0a")
    moderate, _ = worlds("T2")
    strong, _ = worlds("T2_strong")
    for g in GROUPS:
        assert np.linalg.norm(moderate.groups[g] - t0a.groups[g]) < np.linalg.norm(strong.groups[g] - t0a.groups[g])


def test_t2_strong_is_built_on_t0a_with_nothing_planted_and_its_own_occupancy_noise(worlds):
    _, truth = worlds("T2_strong")
    t0_occ = worlds("T0a")[1]["occupancy"]
    for g in GROUPS:
        assert not np.any(truth["planted_residual"][g]) and not np.any(truth["planted_spectral"][g])
        np.testing.assert_allclose(truth["clean_energy"][g], truth["physics_energy"][g], atol=1e-12)
        np.testing.assert_array_equal(truth["occupancy"][g], t0_occ[g])
    joined = " ".join(truth["switched_off"])
    assert "two thermal masses" in joined and "occupancy noise" in joined and "shifted schedule" in joined


@pytest.mark.parametrize("variant", ("T2", "T2_strong"))
def test_matched_pair_and_mismatch_gap_work_for_both_severities(variant):
    from pi5rc_Benchmark.toy_variants import matched_pair, mismatch_gap

    (c0, _), (cv, tv) = matched_pair(DATASETS, CALENDAR, 20261001, variant=variant)
    for g, digest in T0_GOLDEN.items():
        assert hashlib.sha256(c0.groups[g].tobytes()).hexdigest() == digest
    assert tv["variant"] == variant
    seen = []
    gap = mismatch_gap(DATASETS, CALENDAR, groups=("S",), seeds=(1,), variant=variant,
                       nrmse_fn=lambda c, t, g, s: seen.append(t.get("variant", "T0")) or (10.0 if t.get("variant") == variant else 4.0))
    assert gap["per_group"] == {"S": 6.0} and sorted(seen) == sorted(["T0", variant])


def test_mismatch_gap_defaults_to_the_moderate_t2():
    from pi5rc_Benchmark.toy_variants import mismatch_gap

    seen = []
    mismatch_gap(DATASETS, CALENDAR, groups=("S",), seeds=(1,), nrmse_fn=lambda c, t, g, s: seen.append(t.get("variant", "T0")) or 0.0)
    assert sorted(seen) == ["T0", "T2"]
