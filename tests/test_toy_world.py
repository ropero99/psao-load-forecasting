"""Four-group toy campaign: shape, reproducibility, schedule structure and recoverability."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc.cop import COP_0
from pi5rc.fit_real import fit_group
from pi5rc.forecast import group_model
from pi5rc_Benchmark.toy_world import AUXILIARY, MEAN_ENERGY, make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"
pytestmark = pytest.mark.skipif(
    not CALENDAR.exists() or not (DATASETS / "ee-ia-consumo-circuitos/consumo-circuitos.csv").exists(),
    reason="the measured campaign or its calendar is not present",
)


@pytest.fixture(scope="module")
def toy():
    return make_toy_campaign(DATASETS, CALENDAR)


def test_toy_shapes_and_reproducibility(toy):
    campaign, _truth = toy
    assert tuple(campaign.groups) == ("S", "A", "C", "L")
    assert all(v.shape == (6552,) and np.all(v >= 0) for v in campaign.groups.values())
    again, _ = make_toy_campaign(DATASETS, CALENDAR)
    for g in campaign.groups:
        np.testing.assert_array_equal(campaign.groups[g], again.groups[g])
    other, _ = make_toy_campaign(DATASETS, CALENDAR, seed=7)
    assert not np.allclose(campaign.groups["C"], other.groups["C"])


def test_toy_levels_follow_the_target_and_schedule_structure(toy):
    campaign, truth = toy
    for g, mean in MEAN_ENERGY.items():
        on = truth["occupancy"][g] == 1
        assert 0.3 * mean < campaign.groups[g][on].mean() < 3.0 * mean
    for g in ("A", "C"):
        off = truth["occupancy"][g] == 0
        assert abs(np.median(campaign.groups[g][off]) - AUXILIARY[g]) < 0.05
    for g in ("S", "L"):
        assert np.all(truth["occupancy"][g] == 1)
    assert COP_0 == 3.0


def test_toy_group_is_recoverable_by_the_fit(toy):
    """The fit of a toy group reproduces its validation energy within a few per cent NRMSE."""
    campaign, truth = toy
    g = "C"
    occ = truth["occupancy"][g]
    result = fit_group(
        campaign.groups[g], campaign.outdoor, occ, campaign.blocks, auxiliary=AUXILIARY[g],
        seed=42, mu_grid=(1e-3,), max_nfev=150,
    )
    v = campaign.blocks["validation"]
    end = v.stop
    pred = group_model(result["theta"], result["psi"], campaign.outdoor[:end], occ[:end], auxiliary=AUXILIARY[g])["energy"]
    nrmse = 100 * np.sqrt(np.mean((pred[v] - campaign.groups[g][v]) ** 2)) / campaign.groups[g][v].mean()
    assert nrmse < 15.0, nrmse


def test_fit_reaches_the_same_basin_for_every_seed_on_an_always_conditioned_group(toy):
    """Regression: the loss of group L was multimodal in the gain intensity and a low-gain start fell in a
    bad basin (validation loss 0.036 against 0.001) for some seeds; the three diverse starts must not."""
    from pi5rc.occupancy import build_occupancy, load_calendar

    campaign, _truth = toy
    occ = build_occupancy(campaign.timestamps, "L", load_calendar(CALENDAR))
    for seed in (2, 3, 8):
        result = fit_group(campaign.groups["L"], campaign.outdoor, occ, campaign.blocks, auxiliary=0.0,
                           seed=seed, mu_grid=(1e-3,), max_nfev=400)
        assert result["mu_validation_data_loss"][0] < 0.005, (seed, result["mu_validation_data_loss"])


def test_default_toy_keeps_the_levels_and_the_true_time_constants_of_the_base_world(toy):
    """The planted parts have zero mean: group totals stay at the base world's, and the truth keeps tau 5/6/4/7 h."""
    from pi5rc_Benchmark.toy_world import TRUE_TAU_HOURS

    campaign, truth = toy
    base, base_truth = make_toy_campaign(DATASETS, CALENDAR, variant="T0_base")
    assert TRUE_TAU_HOURS == {"S": 5.0, "A": 6.0, "C": 4.0, "L": 7.0}
    for g in campaign.groups:
        np.testing.assert_array_equal(truth["parameters"][g], base_truth["parameters"][g])
        assert abs(campaign.groups[g].mean() / base.groups[g].mean() - 1) < 0.02
        assert not np.array_equal(campaign.groups[g], base.groups[g])
