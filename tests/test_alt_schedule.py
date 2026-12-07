"""M1: the alternative schedule of groups A and C (protocol v09, 'The study'), parameters from training only."""

import numpy as np
import pytest

from pi5rc.occupancy import build_occupancy
from pi5rc_Benchmark.alt_schedule import build_alternative_occupancy

WEEKS = 20
N = 24 * 7 * WEEKS
STAMPS = np.datetime64("2024-01-01T00", "h") + np.arange(N)  # a Monday
DAY = STAMPS.astype("datetime64[D]")
HOUR = (STAMPS - DAY.astype("datetime64[h]")).astype(int)
WEEKDAY = (DAY.astype(int) + 3) % 7
TRAIN = slice(0, 24 * 7 * 15)
CAL = {
    "opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 6, "end_hour": 18},
    "terms": [{"start": "2024-01-01", "end": "2024-03-10"}],  # the first ten weeks
    "excluded_periods": [],
    "holidays": [{"date": "2024-02-05", "status": "read"}],  # a Monday inside the term
}


def _series(active):
    """Low at night, high in the day hours of the days `active(day_index, weekday)` says are active."""
    out = np.full(N, 1.0)
    for d in range(N // 24):
        wd = (np.datetime64("2024-01-01", "D") + np.timedelta64(d, "D")).astype(int) + 3
        if active(d, wd % 7):
            out[d * 24 + 6 : d * 24 + 18] = 11.0
    return out


def test_a_category_the_calendar_calls_open_but_the_data_show_idle_is_closed():
    # Fridays are idle in the data although the nominal calendar opens them.
    series = _series(lambda d, wd: wd <= 3)
    o = build_alternative_occupancy(STAMPS, series, "A", CAL, TRAIN)
    day_hours = (HOUR >= 6) & (HOUR < 18)
    fridays = (WEEKDAY == 4) & day_hours & (DAY < np.datetime64("2024-03-11"))
    thursdays = (WEEKDAY == 3) & day_hours & (DAY < np.datetime64("2024-03-11")) & (DAY != np.datetime64("2024-02-05"))
    assert not o[fridays].any() and o[thursdays].all()
    assert not o[~day_hours].any()


def test_an_outside_term_category_the_data_show_active_is_open_for_group_c():
    series = _series(lambda d, wd: wd <= 4)
    nominal = build_occupancy(STAMPS, "C", CAL)
    o = build_alternative_occupancy(STAMPS, series, "C", CAL, TRAIN)
    outside = (DAY >= np.datetime64("2024-03-11")) & (WEEKDAY <= 4) & (HOUR >= 6) & (HOUR < 18)
    assert not nominal[outside].any() and o[outside].all()


def test_a_category_with_fewer_than_three_training_days_falls_back_to_the_nominal_rule():
    series = _series(lambda d, wd: wd <= 4)  # the single training holiday looks active in the data
    o = build_alternative_occupancy(STAMPS, series, "A", CAL, TRAIN)
    holiday = (DAY == np.datetime64("2024-02-05")) & (HOUR >= 6) & (HOUR < 18)
    assert not o[holiday].any()  # nominal: a holiday is closed


def test_parameters_come_from_the_training_block_alone():
    series = _series(lambda d, wd: wd <= 4)
    other = series.copy()
    other[TRAIN.stop :] = 1.0  # validation and test look idle
    a = build_alternative_occupancy(STAMPS, series, "A", CAL, TRAIN)
    b = build_alternative_occupancy(STAMPS, other, "A", CAL, TRAIN)
    np.testing.assert_array_equal(a, b)


def test_groups_without_a_schedule_are_refused():
    with pytest.raises(ValueError):
        build_alternative_occupancy(STAMPS, _series(lambda d, wd: True), "S", CAL, TRAIN)


def test_the_daytime_window_is_the_calendars_opening_window():
    series = _series(lambda d, wd: wd <= 4)
    cal = {**CAL, "opening_window": {"weekdays": [0, 1, 2, 3, 4], "start_hour": 8, "end_hour": 18}}
    o = build_alternative_occupancy(STAMPS, series, "A", cal, TRAIN)
    weekdays = (WEEKDAY <= 4) & (DAY >= np.datetime64("2024-03-11")) & (DAY < np.datetime64("2024-04-01"))
    on = o[weekdays & (HOUR >= 8) & (HOUR < 18)]
    off = o[weekdays & ((HOUR < 8) | (HOUR >= 18))]
    assert not off.any() and on.size and on.all()
