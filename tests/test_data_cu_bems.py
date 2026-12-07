"""Loader of the second dataset (CU-BEMS, Bangkok 2019): same Campaign shape, blocks and origins as the campus loader."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc_Benchmark.data_cu_bems import CALENDAR, load_cu_bems, make_splits
from pi5rc_Benchmark.splits import block_slices, origin_indices

DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def test_splits_have_the_pilot_block_sizes_and_daily_origins():
    stamps = np.datetime64("2019-02-13T00", "h") + np.arange(6552).astype("timedelta64[h]")
    splits = make_splits(stamps)
    blocks = block_slices(splits, stamps)
    assert [(b.stop - b.start) for b in blocks.values()] == [4824, 576, 1152]
    assert len(splits["origins"]["validation"]) == 24 and len(splits["origins"]["test"]) == 48
    idx = origin_indices(splits, stamps, "test")
    assert idx[0] == blocks["test"].start and idx[-1] + 24 == blocks["test"].stop and np.all(np.diff(idx) == 24)


@pytest.mark.skipif(not (DATASETS / "cu-bems-chulalongkorn-2019/groups-hourly.csv").exists(), reason="CU-BEMS files are not present")
def test_the_campaign_has_four_complete_groups_and_the_declared_window():
    c = load_cu_bems(DATASETS)
    assert set(c.groups) == {"S", "A", "C", "L"} and len(c.timestamps) == 6552 == len(c.outdoor)
    assert str(c.timestamps[0]) == "2019-02-13T00" and str(c.timestamps[-1]) == "2019-11-12T23"
    assert all(np.isfinite(v).all() and v.shape == (6552,) for v in c.groups.values())
    assert np.isfinite(c.outdoor).all() and 15 < c.outdoor.mean() < 35
    assert (DATASETS / CALENDAR).exists()
