"""Alternative schedule o_k of the scheduled groups A and C (protocol v09, 'The study').

Every parameter comes from the training block. A training day is labelled active when the mean
consumption between 06:00 and 18:00 exceeds night + 0.5 x (median weekday daytime mean minus night),
night being the median consumption between 00:00 and 05:00 over the training block and the median taken
over training weekdays. A calendar category is the weekday of the week crossed with {inside term, outside
term, holiday or excluded period}; it is active when at least half of its training days are labelled
active. A category with fewer than 3 training days falls back to the nominal rule. o_k is 1 between 06:00
and 18:00 on the days of an active category, and is applied by calendar category, never by the day's own
consumption.
"""

from __future__ import annotations

import numpy as np

from pi5rc.occupancy import _in_ranges, build_occupancy

MIN_CATEGORY_DAYS = 3
ACTIVE_FRACTION = 0.5
GAIN = 0.5
NIGHT_HOURS = (0, 6)  # protocol: night is the median consumption between 00:00 and 05:00


def day_hours(calendar):
    """The daytime window of the schedule rule: the opening window of the calendar (06:00 to 18:00 for the campus)."""
    window = calendar["opening_window"]
    return int(window["start_hour"]), int(window["end_hour"])


def _categories(day, calendar):
    """Category id per day: weekday (0 to 6) x 3 + {0 inside term, 1 outside term, 2 holiday or excluded}."""
    weekday = (day.astype(np.int64) + 3) % 7
    holiday = np.isin(day, np.array([np.datetime64(h["date"], "D") for h in calendar["holidays"] if h.get("status") == "read"], dtype="datetime64[D]"))
    excluded = _in_ranges(day, calendar["excluded_periods"])
    in_term = _in_ranges(day, calendar["terms"])
    kind = np.where(holiday | excluded, 2, np.where(in_term, 0, 1))
    return weekday * 3 + kind


def build_alternative_occupancy(timestamps, series, group, calendar, train):
    """o_k as a 0/1 integer array over hourly `timestamps`; `train` is the training slice."""
    if group not in ("A", "C"):
        raise ValueError("The alternative schedule exists for the scheduled groups A and C only")
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    series = np.asarray(series, float)
    day_all = stamps.astype("datetime64[D]")
    hour = (stamps - day_all.astype("datetime64[h]")).astype(int)
    train_idx = np.arange(len(stamps))[train]
    train_days = np.unique(day_all[train_idx])
    nominal = build_occupancy(stamps, group, calendar)

    night_mask = (hour >= NIGHT_HOURS[0]) & (hour < NIGHT_HOURS[1])
    night = float(np.median(series[train_idx][night_mask[train_idx]]))
    start_hour, end_hour = day_hours(calendar)
    day_mask = (hour >= start_hour) & (hour < end_hour)
    daytime = {}
    for d in train_days:
        sel = train_idx[(day_all[train_idx] == d) & day_mask[train_idx]]
        if len(sel):
            daytime[d] = float(series[sel].mean())
    weekdays = [v for d, v in daytime.items() if (d.astype(np.int64) + 3) % 7 <= 4]
    if not weekdays:
        raise ValueError("The training block holds no weekday to calibrate the schedule")
    threshold = night + GAIN * (float(np.median(weekdays)) - night)

    category_all = _categories(day_all, calendar)
    train_cat = _categories(train_days, calendar)
    active = {}
    for cat in np.unique(train_cat):
        days = train_days[train_cat == cat]
        labels = [daytime[d] > threshold for d in days if d in daytime]
        if len(labels) >= MIN_CATEGORY_DAYS:
            active[int(cat)] = np.mean(labels) >= ACTIVE_FRACTION

    out = np.zeros(len(stamps), dtype=int)
    for cat in np.unique(category_all):
        rows = (category_all == cat) & day_mask
        if int(cat) in active:
            out[rows] = int(active[int(cat)])
        else:
            out[rows] = nominal[rows]
    return out
