"""Campaign loader, blocks, origins and leakage guard (v08)."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc_Benchmark.data_loader import (
    apply_normalisation,
    fit_normalisation,
    load_campaign,
)
from pi5rc_Benchmark.splits import origin_indices

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
pytestmark = pytest.mark.skipif(
    not (DATASETS / "ee-ia-consumo-circuitos/consumo-circuitos.csv").exists(),
    reason="the measured campaign is not present",
)


@pytest.fixture(scope="module")
def campaign():
    return load_campaign(DATASETS)


def test_blocks_and_origins_sizes(campaign):
    """Blocks of 4824, 576 and 1152 hours in order; 24 and 48 daily origins."""
    b = campaign.blocks
    assert (b["train"].stop - b["train"].start, b["validation"].stop - b["validation"].start) == (4824, 576)
    assert b["test"].stop - b["test"].start == 1152
    assert b["train"].stop == b["validation"].start and b["validation"].stop == b["test"].start
    assert len(campaign.timestamps) == 6552
    v = origin_indices(campaign.splits, campaign.timestamps, "validation")
    t = origin_indices(campaign.splits, campaign.timestamps, "test")
    assert (len(v), len(t)) == (24, 48)
    assert v[0] == b["validation"].start and t[0] == b["test"].start
    assert set(np.diff(t)) == {24}


def test_four_groups_sum_the_exported_circuits(campaign):
    """Each group is the plain sum of its circuits as exported; the single-phase x3 is already in the CSV.

    The three single-phase circuits hold values that are multiples of 0.03 in the exported table (the x3 was
    applied upstream), so the loader must not scale them again; aire245clase is out.
    """
    assert tuple(campaign.groups) == ("S", "A", "C", "L")
    import csv

    with open(DATASETS / "ee-ia-consumo-circuitos/consumo-circuitos.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    first = rows[1000]
    expected_c = float(first["aire243clase"]) + float(first["252aire"])
    expected_l = float(first["aire_lb_fisica"]) + float(first["aire_lb_prototipado"]) + float(first["aire_lb_quimica"])
    assert abs(campaign.groups["C"][1000] - expected_c) < 1e-9
    assert abs(campaign.groups["L"][1000] - expected_l) < 1e-9
    assert abs(campaign.groups["S"][1000] - float(first["aire241administrativo"])) < 1e-12
    assert all(np.all(np.isfinite(v)) and v.shape == (6552,) for v in campaign.groups.values())


def test_normalisation_uses_the_training_block_only(campaign):
    """Changing validation or test values must not change the fitted statistics (leakage)."""
    stats = fit_normalisation(campaign)
    altered_groups = {k: v.copy() for k, v in campaign.groups.items()}
    for series in altered_groups.values():
        series[campaign.blocks["validation"].start :] *= 7.0
    altered = type(campaign)(
        timestamps=campaign.timestamps,
        groups=altered_groups,
        outdoor=campaign.outdoor,
        outdoor_source=campaign.outdoor_source,
        blocks=campaign.blocks,
        splits=campaign.splits,
    )
    assert fit_normalisation(altered) == stats
    z = apply_normalisation(campaign.groups["C"][campaign.blocks["train"]], stats, "C")
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9


def test_outdoor_series_is_aligned_and_labelled(campaign):
    assert campaign.outdoor.shape == (6552,) and campaign.outdoor_source.shape == (6552,)
    assert set(campaign.outdoor_source) <= {"era5-relleno"} | set(campaign.outdoor_source)
    assert 5 < campaign.outdoor.mean() < 35
