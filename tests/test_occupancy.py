"""o_k of the four groups (r15 A1, protocol v08): window, terms, exclusions and one calendar file."""

import json
from pathlib import Path

import numpy as np
import pytest

from pi5rc.occupancy import build_occupancy, load_calendar

CALENDAR = Path(__file__).resolve().parents[1] / "datasets/ee-ia-consumo-circuitos/calendar-2024-2025.json"


def hours(start, end):
    return np.arange(np.datetime64(start, "h"), np.datetime64(end, "h"))


@pytest.fixture
def calendar():
    return {
        "opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 6, "end_hour": 18},
        "terms": [
            {"name": "t1", "start": "2024-10-28", "end": "2024-12-21"},
            {"name": "t2", "start": "2025-01-27", "end": "2025-03-08"},
            {"name": "t3", "start": "2025-03-31", "end": "2025-06-30"},
        ],
        "excluded_periods": [{"name": "Holy Week", "start": "2025-04-14", "end": "2025-04-20"}],
        "holidays": [
            {"date": "2024-11-04", "name": "test holiday", "status": "read"},
            {"date": "2025-06-02", "name": "unknown one", "status": "unknown"},
        ],
    }


def test_occupancy_always_conditioned(calendar):
    t = hours("2024-12-23T00", "2025-01-05T00")
    for group in ("S", "L"):
        assert build_occupancy(t, group, calendar).tolist() == [1] * len(t)


def test_occupancy_window(calendar):
    t = hours("2024-11-05T00", "2024-11-10T00")  # Tuesday to Saturday, inside term 1
    for group in ("A", "C"):
        o = build_occupancy(t, group, calendar)
        days = (t.astype("datetime64[D]").astype(int) + 3) % 7
        hr = (t - t.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
        expected = ((days < 5) & (hr >= 6) & (hr < 18)).astype(int)
        np.testing.assert_array_equal(o, expected)
    assert build_occupancy(hours("2024-11-05T05", "2024-11-05T06"), "C", calendar)[0] == 0
    assert build_occupancy(hours("2024-11-05T06", "2024-11-05T07"), "C", calendar)[0] == 1
    assert build_occupancy(hours("2024-11-05T17", "2024-11-05T18"), "C", calendar)[0] == 1
    assert build_occupancy(hours("2024-11-05T18", "2024-11-05T19"), "C", calendar)[0] == 0


def test_occupancy_terms(calendar):
    vacation = hours("2025-01-06T00", "2025-01-07T00")  # a Monday inside the 2024-12-22 to 2025-01-26 vacation
    assert build_occupancy(vacation, "C", calendar).sum() == 0
    assert build_occupancy(vacation, "A", calendar).sum() == 12  # offices work all year
    holy = hours("2025-04-15T00", "2025-04-16T00")  # a Tuesday of Holy Week
    assert build_occupancy(holy, "C", calendar).sum() == 0
    assert build_occupancy(holy, "A", calendar).sum() == 12
    outside = hours("2025-03-17T00", "2025-03-18T00")  # between terms
    assert build_occupancy(outside, "C", calendar).sum() == 0
    pre_term = hours("2024-10-09T00", "2024-10-10T00")  # before the first term
    assert build_occupancy(pre_term, "C", calendar).sum() == 0


def test_occupancy_holidays_read_only_and_unknown_ignored(calendar):
    read = hours("2024-11-04T00", "2024-11-05T00")  # a Monday inside the term, marked as read
    for group in ("A", "C"):
        assert build_occupancy(read, group, calendar).sum() == 0
    unknown = hours("2025-06-02T00", "2025-06-03T00")  # status unknown: left out of the computation
    assert build_occupancy(unknown, "C", calendar).sum() == 12


def test_occupancy_rejects_unknown_group(calendar):
    with pytest.raises(ValueError):
        build_occupancy(hours("2024-11-05T00", "2024-11-06T00"), "Z", calendar)


def test_occupancy_single_calendar():
    """Terms, exclusions and holidays come from the one calendar file."""
    if not CALENDAR.exists():
        pytest.skip("calendar file not present")
    calendar = load_calendar(CALENDAR)
    assert calendar["operator_confirmed"] in (True, False)
    assert [t["start"] for t in calendar["terms"]] == ["2024-10-28", "2025-01-27", "2025-03-31"]
    assert calendar["excluded_periods"][0]["start"] == "2025-04-14"
    t = hours("2025-04-15T00", "2025-04-16T00")
    assert build_occupancy(t, "C", calendar).sum() == 0
    with pytest.raises(ValueError):
        broken = {k: v for k, v in calendar.items() if k != "terms"}
        path = Path("/tmp/_broken_calendar.json")
        path.write_text(json.dumps(broken))
        load_calendar(path)


def test_occupancy_real_calendar_holidays_switch_off_the_scheduled_groups():
    """The verified national holidays of the single calendar file are not scheduled days."""
    if not CALENDAR.exists():
        pytest.skip("calendar file not present")
    calendar = load_calendar(CALENDAR)
    read = [h for h in calendar["holidays"] if h["status"] == "read"]
    assert len(read) >= 4 and calendar["operator_confirmed"] is True
    day = hours("2025-01-01T00", "2025-01-02T00")  # Ano Nuevo, a Wednesday in the vacation
    for group in ("A", "C"):
        assert build_occupancy(day, group, calendar).sum() == 0
    assert build_occupancy(day, "S", calendar).sum() == 24
    held = hours("2024-11-11T00", "2024-11-12T00")  # operator: classes held normally
    assert build_occupancy(held, "C", calendar).sum() == 12
