"""Loader of the second dataset: CU-BEMS (Chulalongkorn University building, Bangkok, 2019; figshare
10.6084/m9.figshare.11726517, CC BY 4.0). Same `Campaign` shape as `data_loader.load_campaign`, so every driver
runs on it unchanged. The four group series are built by `exploration/cu-bems/build_groups.py` (declared in
odd/tasks/second-dataset-cu-bems.md before any modelling); the hourly outdoor temperature is the Open-Meteo
historical API (ERA5 reanalysis, CC BY 4.0) at the building. Blocks have the sizes of the pilot (4824, 576 and
1152 hours, chronological) with daily forecast origins.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .data_loader import Campaign
from .splits import block_slices

FOLDER = "cu-bems-chulalongkorn-2019"
CALENDAR = f"{FOLDER}/calendar-2019-th.json"
GROUPS_FILE = f"{FOLDER}/groups-hourly.csv"
WEATHER_FILE = f"{FOLDER}/weather-bangkok-hourly.csv"
SIZES = {"train": 4824, "validation": 576, "test": 1152}


def _label(stamp):
    return str(np.datetime64(stamp, "h")).replace("T", " ") + ":00"


def make_splits(timestamps):
    """Chronological blocks and daily origins in the format of `splits.load_splits`."""
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    if len(stamps) != sum(SIZES.values()):
        raise ValueError(f"The window must hold {sum(SIZES.values())} hours")
    blocks, origins, start = {}, {}, 0
    for name, rows in SIZES.items():
        stop = start + rows
        blocks[name] = {"start": _label(stamps[start]), "end": _label(stamps[stop - 1]), "rows": rows}
        if name != "train":
            origins[name] = [_label(stamps[i]) for i in range(start, stop, 24)]
            blocks[name]["origins"] = len(origins[name])
        start = stop
    return {"blocks": blocks, "origins": origins, "forecast_horizons_hours": [1, 24], "context_window_hours": 168,
            "method": "chronological blocks in the order train, validation, test; rolling forecast origins every 24 hours inside validation and test"}


def load_cu_bems(root):
    """`root` is the datasets directory."""
    root = Path(root)
    with open(root / GROUPS_FILE, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    stamps = np.array([r["timestamp"].replace(" ", "T")[:13] for r in rows], dtype="datetime64[h]")
    groups = {g: np.array([float(r[g]) for r in rows]) for g in ("S", "A", "C", "L")}
    with open(root / WEATHER_FILE, newline="", encoding="utf-8") as fh:
        weather = list(csv.DictReader(fh))
    weather_stamps = np.array([r["timestamp"].replace(" ", "T")[:13] for r in weather], dtype="datetime64[h]")
    if not np.array_equal(stamps, weather_stamps):
        raise ValueError("Consumption and outdoor temperature must share the same hourly axis")
    splits = make_splits(stamps)
    return Campaign(timestamps=stamps, groups=groups, outdoor=np.array([float(r["temperature_c"]) for r in weather]),
                    outdoor_source=np.array(["open-meteo-era5"] * len(weather)), blocks=block_slices(splits, stamps), splits=splits)
