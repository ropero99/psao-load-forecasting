"""Training sub-windows shared by E4 and E8 (odd/tasks/physics-once.md, S4): the first, the last and the central
80 per cent of the training slice; none of them touches a schedule."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# A sub-window with fewer usable hours than one week (the 168 h forecast context, and the shortest span that still holds
# a full weekly cycle of the load) is reported as unusable rather than fitted: seven physical parameters are not
# identified from a few days. A declared default, overridable per call.
MIN_USABLE_HOURS = 168


class Window(NamedTuple):
    """A sub-window with the number of usable (unmasked) hours it holds and whether that reaches the minimum."""

    window: slice
    usable_hours: int
    usable: bool


def _valid_array(valid, stop):
    valid = np.asarray(valid)
    if valid.ndim != 1 or valid.size < stop:
        raise ValueError(f"valid must be a one-dimensional array covering the hours up to {stop}, got shape {valid.shape}")
    return valid.astype(bool)


def sub_windows(train, valid=None, min_usable=MIN_USABLE_HOURS):
    """The first, last and central 80 per cent of the training slice, as slices (valid None: today's behaviour).

    With `valid` (boolean per hour of the whole series, True = usable) each entry is a `Window(window, usable_hours,
    usable)`: the slice, its number of usable hours and whether that is at least `min_usable`. Windows below the minimum
    stay in the dict marked unusable, never silently used or dropped."""
    start, stop = train.start, train.stop
    n = stop - start
    k = int(round(0.8 * n))
    shift = (n - k) // 2
    windows = {"first_80": slice(start, start + k), "last_80": slice(stop - k, stop), "central_80": slice(start + shift, start + shift + k)}
    if valid is None:
        return windows
    valid = _valid_array(valid, stop)
    out = {}
    for name, w in windows.items():
        count = int(valid[w].sum())
        out[name] = Window(w, count, count >= min_usable)
    return out


def usable_counts(valid, blocks):
    """Usable (unmasked) hours per block, {name: count}; with valid None the block lengths. For the reports."""
    if valid is None:
        return {name: b.stop - b.start for name, b in blocks.items()}
    valid = _valid_array(valid, max(b.stop for b in blocks.values()))
    return {name: int(valid[b].sum()) for name, b in blocks.items()}


def range_interval(values):
    """[min, max] of the values over the fits; a range, not a confidence interval."""
    values = [float(v) for v in values]
    return [min(values), max(values)] if values else None
