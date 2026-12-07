"""Blocks and forecast origins of the measured campaign, read from its splits file (v08)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXPECTED_ROWS = {"train": 4824, "validation": 576, "test": 1152}
EXPECTED_ORIGINS = {"validation": 24, "test": 48}


def load_splits(path):
    """Read splits.json and fail loudly if the declared sizes differ from the protocol's."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, rows in EXPECTED_ROWS.items():
        if data["blocks"][name]["rows"] != rows:
            raise ValueError(f"Block {name} must have {rows} rows")
    for name, count in EXPECTED_ORIGINS.items():
        if len(data["origins"][name]) != count:
            raise ValueError(f"Block {name} must have {count} origins")
    return data


def block_slices(splits, timestamps):
    """Slices of the three blocks over an hourly `timestamps` array, in time order."""
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    out = {}
    for name in ("train", "validation", "test"):
        start = np.datetime64(splits["blocks"][name]["start"].replace(" ", "T"), "h")
        end = np.datetime64(splits["blocks"][name]["end"].replace(" ", "T"), "h")
        i, j = np.searchsorted(stamps, start), np.searchsorted(stamps, end, side="right")
        if j - i != EXPECTED_ROWS[name]:
            raise ValueError(f"Block {name} covers {j - i} hours, not {EXPECTED_ROWS[name]}")
        out[name] = slice(int(i), int(j))
    if not out["train"].stop == out["validation"].start or not (
        out["validation"].stop == out["test"].start
    ):
        raise ValueError("The blocks must be contiguous in the order train, validation, test")
    return out


def origin_indices(splits, timestamps, block):
    """Index in `timestamps` of each daily forecast origin of `block` (the first hour it forecasts)."""
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    idx = []
    for text in splits["origins"][block]:
        position = np.searchsorted(stamps, np.datetime64(text.replace(" ", "T"), "h"))
        idx.append(int(position))
    return idx
