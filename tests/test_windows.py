"""Training sub-windows and usable-hour counts (public level, unit W2). The file did not exist before this unit."""

import numpy as np
import pytest

from pi5rc_Benchmark.windows import MIN_USABLE_HOURS, range_interval, sub_windows, usable_counts


def test_default_windows_are_unchanged():
    w = sub_windows(slice(100, 1100))
    assert w == {"first_80": slice(100, 900), "last_80": slice(300, 1100), "central_80": slice(200, 1000)}
    assert sub_windows(slice(100, 1100), valid=None) == w


def test_range_interval_is_unchanged():
    assert range_interval([3, 1, 2]) == [1.0, 3.0] and range_interval([]) is None


def test_windows_report_their_usable_hours_and_all_true_marks_all_usable():
    train = slice(0, 1000)
    w = sub_windows(train, valid=np.ones(1200, dtype=bool))
    assert set(w) == {"first_80", "last_80", "central_80"}
    for name, ref in sub_windows(train).items():
        assert w[name].window == ref and w[name].usable_hours == 800 and w[name].usable is True


def test_a_window_below_the_minimum_is_marked_unusable_not_dropped():
    train = slice(0, 1000)
    valid = np.ones(1000, dtype=bool)
    valid[:300] = False  # first_80 = [0, 800) keeps 500, last_80 = [200, 1000) keeps 700, central = [100, 900) keeps 600
    w = sub_windows(train, valid=valid, min_usable=650)
    assert (w["first_80"].usable_hours, w["last_80"].usable_hours, w["central_80"].usable_hours) == (500, 700, 600)
    assert (w["first_80"].usable, w["last_80"].usable, w["central_80"].usable) == (False, True, False)
    assert set(w) == {"first_80", "last_80", "central_80"}


def test_the_default_minimum_is_one_week_of_usable_hours():
    assert MIN_USABLE_HOURS == 168
    train = slice(0, 400)  # windows of 320 hours
    valid = np.zeros(400, dtype=bool)
    valid[:167] = True
    w = sub_windows(train, valid=valid)
    assert w["first_80"].usable_hours == 167 and w["first_80"].usable is False
    valid[167] = True
    assert sub_windows(train, valid=valid)["first_80"].usable is True


def test_valid_shorter_than_the_train_block_raises():
    with pytest.raises(ValueError, match="valid"):
        sub_windows(slice(0, 1000), valid=np.ones(999, dtype=bool))


def test_usable_counts_per_block():
    valid = np.ones(160, dtype=bool)
    valid[10:20] = False
    valid[110:111] = False
    blocks = {"train": slice(0, 100), "validation": slice(100, 130), "test": slice(130, 160)}
    assert usable_counts(valid, blocks) == {"train": 90, "validation": 29, "test": 30}
    assert usable_counts(None, blocks) == {"train": 100, "validation": 30, "test": 30}
    with pytest.raises(ValueError, match="valid"):
        usable_counts(np.ones(150, dtype=bool), blocks)
