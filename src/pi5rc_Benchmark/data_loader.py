"""Loader of the measured campaign: four group series, outdoor temperature, blocks, normalisation (v08).

No pandas. The group series sum each group's circuits as exported (the x3 of the three single-phase
circuits, A4, is already in the table and is not applied again) and leave out aire245clase. Normalisation statistics are fitted on the training block
only; reading the validation or test block never changes them.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pi5rc.groups import EXCLUDED_CIRCUITS, four_group_series

from .splits import block_slices, load_splits

CONSUMPTION = "ee-ia-consumo-circuitos/consumo-circuitos.csv"
TEMPERATURE = "ee-ia-consumo-circuitos/temperatura-exterior.csv"
SPLITS = "campus-measured-hourly-2024-2025/splits.json"


@dataclass(frozen=True)
class Campaign:
    timestamps: np.ndarray  # datetime64[h], hour-start labels, America/Bogota local time
    groups: dict  # group name -> hourly kWh array (S, A, C, L)
    outdoor: np.ndarray  # degrees Celsius
    outdoor_source: np.ndarray  # source flag per hour
    blocks: dict  # block name -> slice
    splits: dict


def _stamp(text):
    return np.datetime64(text.strip().replace(" ", "T"), "h")


def load_campaign(root):
    """`root` is the datasets directory (the one holding ee-ia-consumo-circuitos)."""
    root = Path(root)
    with open(root / CONSUMPTION, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    stamps = np.array([_stamp(r["timestamp"]) for r in rows], dtype="datetime64[h]")
    circuits = {
        name: np.array([float(r[name]) for r in rows])
        for name in rows[0]
        if name != "timestamp"
    }
    with open(root / TEMPERATURE, newline="", encoding="utf-8") as handle:
        temp_rows = list(csv.DictReader(handle))
    temp_stamps = np.array([_stamp(r["fecha_hora"]) for r in temp_rows], dtype="datetime64[h]")
    if not np.array_equal(stamps, temp_stamps):
        raise ValueError("Consumption and outdoor temperature must share the same hourly axis")
    groups = four_group_series(circuits)
    splits = load_splits(root / SPLITS)
    return Campaign(
        timestamps=stamps,
        groups=groups,
        outdoor=np.array([float(r["temperatura_c"]) for r in temp_rows]),
        outdoor_source=np.array([r["fuente"] for r in temp_rows]),
        blocks=block_slices(splits, stamps),
        splits=splits,
    )


def fit_normalisation(campaign):
    """Mean and standard deviation of each group series and of the outdoor temperature,
    computed on the training block ONLY."""
    train = campaign.blocks["train"]
    stats = {}
    for name, series in {**campaign.groups, "outdoor": campaign.outdoor}.items():
        values = np.asarray(series[train], dtype=float)
        std = float(values.std())
        if std <= 0:
            raise ValueError(f"The training block of {name} has no variation")
        stats[name] = (float(values.mean()), std)
    return stats


def apply_normalisation(series, stats, name):
    mean, std = stats[name]
    return (np.asarray(series, dtype=float) - mean) / std


__all__ = [
    "EXCLUDED_CIRCUITS",
    "Campaign",
    "apply_normalisation",
    "fit_normalisation",
    "load_campaign",
]
