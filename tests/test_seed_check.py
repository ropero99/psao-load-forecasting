"""The determinism of the physics fit is checked, not assumed (odd/tasks/physics-once.md, S3)."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc.occupancy import load_calendar
from pi5rc_Benchmark.seed_check import VARIANTS, relative_spread, physics_seed_sensitivity
from pi5rc_Benchmark.toy_world import make_toy_campaign

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
CALENDAR = DATASETS / "ee-ia-consumo-circuitos/calendar-2024-2025.json"


def test_relative_spread_is_the_largest_range_over_the_mean_of_each_parameter():
    thetas = [np.array([1.0, 10.0]), np.array([1.0, 10.1]), np.array([1.0, 9.9])]
    assert abs(relative_spread(thetas) - 0.2 / 10.0) < 1e-12
    assert relative_spread([np.array([2.0, 3.0])] * 3) == 0.0


@pytest.mark.skipif(not CALENDAR.exists(), reason="the campaign or its calendar is not present")
def test_the_check_reports_a_spread_per_option_set_and_group_on_the_toy():
    campaign, _ = make_toy_campaign(DATASETS, CALENDAR)
    out = physics_seed_sensitivity(campaign, load_calendar(CALENDAR), seeds=(42,), repetitions=3, workers=10, fit_kwargs={"mu_grid": (1e-3,), "max_nfev": 30})
    assert set(out["max_relative_spread"]) == set(VARIANTS) and len(out["seeds"]) == 3
    assert set(out["max_relative_spread"]["default"]) == {"S", "A", "C", "L"} and set(out["max_relative_spread"]["single_damping"]) == {"A", "C"}
    assert set(out["max_relative_spread"]["aggregate"]) == {"aggregate"} and set(out["max_relative_spread"]["prior_tau_2.5h"]) == {"S", "L"}
    assert np.isfinite(out["max_over_all"]) and isinstance(out["above_1_percent"], bool)
