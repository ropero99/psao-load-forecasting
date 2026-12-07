"""Public cases (Annex 71 N2, O5; NZERTF Y1, Y2): UTC axis, kWh, outdoor gaps, mask, mode, blocks, origins (S21, S23).

Synthetic tests need no data; the dataset tests skip when the datasets folder is absent."""

from pathlib import Path

import numpy as np
import pytest

from pi5rc_Benchmark.data_public import (
    PublicCase,
    describe,
    interpolate_short_gaps,
    load_public_case,
    mode_by_local_month,
    segment_ids,
    utc_from_cet,
    utc_from_offset,
)
from pi5rc_Benchmark.splits_public import case_blocks, valid_origins

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
HAVE = (DATASETS / "iea-annex71-twin-houses-holzkirchen/splits.json").exists() and (
    DATASETS / "nist-nzertf-instrumented-data/splits.json"
).exists()
needs_data = pytest.mark.skipif(not HAVE, reason="public datasets folder is not present")
CASES = [("annex71", "N2"), ("annex71", "O5"), ("nzertf", "Y1"), ("nzertf", "Y2")]
ROWS = {"N2": (1998, 292, 612), "O5": (542, 136, 226), "Y1": (6456, 768, 1536), "Y2": (6456, 768, 1536)}
USABLE = {"N2": (1714, 292, 612), "O5": (542, 136, 226), "Y1": (6292, 768, 1520), "Y2": (6111, 767, 1502)}
# Real counts of daily origins (validation, test); the explorer estimated N2 5/25, O5 5/9, NZERTF 32/64.
ORIGINS = {"N2": (5, 25), "O5": (5, 9), "Y1": (32, 61), "Y2": (31, 61)}


@pytest.fixture(scope="module")
def cases():
    return {c: load_public_case(DATASETS, d, c) for d, c in CASES}


def toy(mask, segment=None, blocks=None):
    n = len(mask)
    seg = np.zeros(n, dtype=int) if segment is None else np.asarray(segment)
    return PublicCase(
        dataset="annex71", case="N2", timestamps=np.datetime64("2019-01-01T00", "h") + np.arange(n).astype("timedelta64[h]"),
        load=np.ones(n), outdoor=np.zeros(n), setpoint=np.full(n, 21.0), mask=np.asarray(mask, dtype=bool),
        mode=np.full(n, "heating"), aux=np.zeros(n), segment=seg, blocks=blocks or {}, row_offset=0, csv_rows=n,
    )


# ---- synthetic: time axis ----

def test_cet_is_converted_to_utc_by_subtracting_one_hour():
    utc = utc_from_cet(["2019-03-30 23:00:00", "2019-03-31 00:00:00", "2019-03-31 01:00:00"])
    assert utc.tolist() == [np.datetime64("2019-03-30T22", "h"), np.datetime64("2019-03-30T23", "h"), np.datetime64("2019-03-31T00", "h")]
    assert np.all(np.diff(utc).astype(int) == 1)  # naive CET has no DST edge: no hour repeats or disappears


def test_offsets_across_the_2015_fall_back_give_a_gapless_utc_axis():
    texts = ["2015-11-01 00:00:00-04:00", "2015-11-01 01:00:00-04:00", "2015-11-01 01:00:00-05:00", "2015-11-01 02:00:00-05:00"]
    utc = utc_from_offset(texts)
    assert utc.tolist() == [np.datetime64(f"2015-11-01T0{h}", "h") for h in (4, 5, 6, 7)]


def test_offsets_across_the_2014_spring_forward_give_a_gapless_utc_axis():
    texts = ["2014-03-09 01:00:00-05:00", "2014-03-09 03:00:00-04:00", "2014-03-09 04:00:00-04:00"]
    assert utc_from_offset(texts).tolist() == [np.datetime64(f"2014-03-09T0{h}", "h") for h in (6, 7, 8)]


def test_segments_split_on_any_step_other_than_one_hour():
    utc = np.array(["2019-01-01T00", "2019-01-01T01", "2019-01-18T00", "2019-01-18T01"], dtype="datetime64[h]")
    assert segment_ids(utc).tolist() == [0, 0, 1, 1]


# ---- synthetic: outdoor gaps ----

def test_gaps_up_to_six_hours_are_interpolated_linearly_and_longer_ones_stay_nan():
    v = np.array([0.0, np.nan, np.nan, 3.0] + [10.0] + [np.nan] * 6 + [17.0] + [20.0] + [np.nan] * 7 + [28.0])
    out, flag = interpolate_short_gaps(v)
    assert out[1:3].tolist() == [1.0, 2.0]
    assert np.allclose(out[5:11], np.linspace(10, 17, 8)[1:-1]) and flag[5:11].all()
    assert np.isnan(out[13:20]).all() and not flag[13:20].any()
    assert v[1] != v[1]  # the input array is not modified


def test_edge_gaps_and_gaps_across_a_segment_break_stay_nan():
    out, _ = interpolate_short_gaps(np.array([np.nan, 1.0, np.nan, 2.0, 3.0]), segment=[0, 0, 0, 1, 1])
    assert np.isnan(out[0]) and np.isnan(out[2])


def test_mode_by_local_month():
    m = mode_by_local_month([12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    assert m.tolist() == ["heating"] * 4 + ["other"] * 2 + ["cooling"] * 4 + ["other"] * 2


# ---- synthetic: origin rule ----

def test_origin_rule_on_a_clean_block_is_every_24_h_aligned_to_the_block_start():
    case = toy(np.zeros(500), blocks={"test": slice(200, 500)})
    origins, rec = valid_origins(case, "test")
    assert origins.tolist() == list(range(200, 477, 24)) and rec["valid"] == 12 and rec["tail_hours"] == 12
    assert rec["dropped"] == {"context_before_case_start": 0, "context_crosses_segment_gap": 0, "masked_target": 0}


def test_context_before_the_first_row_and_masked_targets_are_dropped_and_counted():
    mask = np.zeros(600, dtype=bool)
    mask[288 + 5] = True  # inside the target of the origin at 288
    case = toy(mask, blocks={"train": slice(0, 480), "validation": slice(480, 600)})
    origins, rec = valid_origins(case, "train")
    assert origins.min() == 168 and 288 not in origins and 264 in origins and 312 in origins
    assert rec["dropped"]["context_before_case_start"] == 7 and rec["dropped"]["masked_target"] == 1
    assert (288, "masked_target") in rec["dropped_origins"]


def test_a_masked_context_hour_does_not_drop_the_origin():
    mask = np.zeros(600, dtype=bool)
    mask[300] = True
    case = toy(mask, blocks={"test": slice(480, 600)})
    origins, _ = valid_origins(case, "test")
    assert origins.tolist() == [480, 504, 528, 552, 576]


def test_the_context_may_reach_into_the_previous_block_but_not_across_a_segment_gap():
    seg = np.concatenate([np.zeros(200, dtype=int), np.ones(300, dtype=int)])  # gap before row 200
    case = toy(np.zeros(500), seg, blocks={"validation": slice(200, 420), "test": slice(420, 500)})
    origins, rec = valid_origins(case, "validation")
    assert origins.tolist() == [368, 392]  # first valid origin 168 h after the segment start
    assert rec["dropped"]["context_crosses_segment_gap"] == 7
    test_origins, _ = valid_origins(case, "test")  # its context lies in the validation block, same segment
    assert test_origins.tolist() == [420, 444, 468]


# ---- synthetic: loader does not alter files ----

@needs_data
def test_the_csv_files_are_never_modified(tmp_path):
    import hashlib
    f = DATASETS / "nist-nzertf-instrumented-data/extracted/nzertf-Y1-hourly.csv"
    before = hashlib.sha256(f.read_bytes()).hexdigest()
    load_public_case(DATASETS, "nzertf", "Y1")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == before == "d03c93731c79e4c42ee62c20c129bd15d87d6a41fa52c3247b06c3283212464c"


# ---- datasets ----

@needs_data
@pytest.mark.parametrize("case", ["N2", "O5", "Y1", "Y2"])
def test_block_rows_equal_splits_json_and_blocks_are_contiguous(cases, case):
    c = cases[case]
    b = case_blocks(c)
    assert tuple(s.stop - s.start for s in (b["train"], b["validation"], b["test"])) == ROWS[case]
    assert b["train"].start == 0 and b["train"].stop == b["validation"].start and b["validation"].stop == b["test"].start
    assert b["test"].stop == len(c.timestamps)


@needs_data
def test_slicing_of_n2_o5_and_y1():
    n2, o5, y1, y2 = (load_public_case(DATASETS, d, c) for d, c in CASES)
    assert (n2.row_offset, len(n2.timestamps), n2.csv_rows) == (0, 2902, 4229)  # unused tail 2902.. dropped
    assert (o5.row_offset, len(o5.timestamps), o5.csv_rows) == (1998, 904, 4229)  # extended segment only
    assert o5.blocks["train"].start == 0 and int(o5.segment.max()) == 0 and int(n2.segment.max()) == 1
    assert (y1.row_offset, len(y1.timestamps), y1.csv_rows) == (0, 8760, 8761)  # closing stamp dropped
    assert (y2.row_offset, len(y2.timestamps), y2.csv_rows) == (0, 8760, 8760)
    assert str(o5.timestamps[0]) == "2019-03-18T18" and str(n2.timestamps[0]) == "2018-12-07T18"  # CET 19:00 -> UTC 18:00


@needs_data
@pytest.mark.parametrize("case", ["Y1", "Y2"])
def test_nzertf_utc_axis_has_no_duplicate_or_missing_hour_across_dst(cases, case):
    t = cases[case].timestamps
    assert np.all(np.diff(t).astype(int) == 1) and len(np.unique(t)) == len(t)


@needs_data
def test_y2_first_validation_hour_is_2015_10_28_0500_utc(cases):
    y2 = cases["Y2"]
    assert str(y2.timestamps[y2.blocks["validation"].start]) == "2015-10-28T05"  # 01:00 -04:00
    i = int(np.searchsorted(y2.timestamps, np.datetime64("2015-11-01T05", "h")))  # the repeated local 01:00 hour
    assert y2.timestamps[i] - y2.timestamps[i - 1] == np.timedelta64(1, "h")


@needs_data
def test_load_is_kwh_per_hour_and_aux_is_zero(cases):
    n2 = cases["N2"]
    assert n2.load[0] == pytest.approx(1.170) and n2.load.max() == pytest.approx(7.36)
    assert cases["Y1"].load[0] == pytest.approx(805.2906847457627 / 1000)
    assert not n2.aux.any() and n2.aux.shape == n2.load.shape


@needs_data
def test_sentinels_become_nan_and_gaps_over_six_hours_stay_masked(cases):
    y1 = cases["Y1"]
    assert np.nanmax(np.abs(y1.outdoor)) < 100
    stamps = y1.timestamps
    s = int(np.searchsorted(stamps, np.datetime64("2013-08-05T13", "h")))  # sentinel run (local 09:00 to 23:00)
    assert np.isnan(y1.outdoor[s : s + 15]).all() and y1.mask[s : s + 15].all()
    assert y1.outdoor_interpolated.sum() > 0
    ok = ~np.isnan(y1.outdoor) & ~y1.outdoor_interpolated
    assert (y1.outdoor_interpolated & np.isnan(y1.outdoor)).sum() == 0 and ok.sum() > 8000


@needs_data
def test_no_nan_run_longer_than_six_hours_was_filled(cases):
    for c in cases.values():
        filled = c.outdoor_interpolated.astype(int)
        edges = np.diff(np.concatenate([[0], filled, [0]]))
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        assert runs.size == 0 or runs.max() <= 6


@needs_data
def test_annex_setpoint_is_the_mean_of_the_seven_room_columns(cases):
    n2 = cases["N2"]
    assert n2.setpoint[0] == pytest.approx(21.0) and not np.isnan(n2.setpoint[n2.blocks["test"]]).any()
    assert set(n2.mode) == {"heating"} and n2.phase is not None and n2.phase[0] == "coheating"
    assert cases["O5"].mode[0] == "heating" and cases["Y1"].phase is None


@needs_data
@pytest.mark.parametrize("case", ["Y1", "Y2"])
def test_nzertf_mode_and_setpoint_follow_the_local_month(cases, case):
    import csv
    root = DATASETS / "nist-nzertf-instrumented-data/extracted"
    with open(root / f"nzertf-{case}-hourly.csv", newline="") as f:
        months = np.array([int(r["timestamp_local"][5:7]) for r in csv.DictReader(f)])[:8760]
    c = cases[case]
    heat, cool = np.isin(months, (12, 1, 2, 3)), np.isin(months, (6, 7, 8, 9))
    assert (c.mode == "heating").tolist() == heat.tolist() and (c.mode == "cooling").tolist() == cool.tolist()
    other = ~heat & ~cool
    assert (c.mode[other] == "other").all()
    # S27: the setpoint follows the outdoor temperature in every month; the months only label the hours
    known = ~np.isnan(c.outdoor)
    assert (c.setpoint[known & (c.outdoor < 21.0)] == 21.0).all() and (c.setpoint[known & (c.outdoor >= 21.0)] == 24.0).all()
    assert np.isnan(c.setpoint[~known]).all() and not np.isnan(c.setpoint[other & known]).any()


@needs_data
@pytest.mark.parametrize("case", ["N2", "O5", "Y1", "Y2"])
def test_usable_hours_per_block_equal_splits_json_and_no_row_is_deleted(cases, case):
    c = cases[case]
    usable = tuple(int((~c.mask[c.blocks[b]]).sum()) for b in ("train", "validation", "test"))
    assert usable == USABLE[case] == tuple(c.expected_usable[b] for b in ("train", "validation", "test"))
    n = len(c.timestamps)
    assert n == sum(ROWS[case]) and all(a.shape[0] == n for a in (c.load, c.outdoor, c.setpoint, c.mask, c.mode, c.aux, c.segment))
    assert c.mask.dtype == bool


@needs_data
def test_masked_rows_stay_in_the_arrays_and_nzertf_flags_are_masked(cases):
    y2 = cases["Y2"]
    assert y2.mask[y2.blocks["train"]].sum() == 345 and np.isnan(y2.load).sum() >= 1
    assert cases["N2"].mask[:284].all() and not cases["N2"].mask[284:1998].all()


@needs_data
@pytest.mark.parametrize("case", ["N2", "O5", "Y1", "Y2"])
def test_valid_origins_counts_per_case(cases, case):
    c = cases[case]
    got = []
    for block in ("validation", "test"):
        origins, rec = valid_origins(c, block)
        sl = c.blocks[block]
        assert np.all(np.diff(origins) % 24 == 0) and np.all((origins - sl.start) % 24 == 0)
        assert rec["valid"] == len(origins) == rec["candidates"] - sum(rec["dropped"].values())
        got.append(len(origins))
    assert tuple(got) == ORIGINS[case]


@needs_data
def test_n2_validation_first_origin_is_168_h_after_the_segment_start(cases):
    n2 = cases["N2"]
    origins, rec = valid_origins(n2, "validation")
    assert origins[0] == n2.blocks["validation"].start + 168
    assert rec["dropped"]["context_crosses_segment_gap"] == 7 and rec["valid"] == 5
    assert valid_origins(n2, "test")[0][0] == n2.blocks["test"].start  # test context lies in the validation block


@needs_data
def test_describe_prints_usable_and_masked_hours_and_flags_differences(cases):
    lines = []
    table = describe(cases["N2"], out=lines.append)
    assert table["train"] == {"rows": 1998, "usable": 1714, "masked": 284, "declared_usable": 1714}
    assert "DIFFERS" not in "\n".join(lines) and any("usable  1714" in line for line in lines)


def test_unknown_dataset_case_pairs_are_refused():
    with pytest.raises(ValueError):
        load_public_case(DATASETS, "annex71", "Y1")
