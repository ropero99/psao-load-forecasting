"""Public cases as one-group, Campaign-like structures (odd/tasks/public-level.md, S21 and S23).

Cases: Annex 71 twin houses N2 and O5 (hourly, timestamp_cet) and NIST NZERTF Y1 and Y2. No pandas; the CSV
files are read and never modified; no row is deleted (a masked hour stays in every array).

Time axis. Annex 71 `timestamp_cet` is NAIVE CET = UTC+1 without daylight saving: it is converted to UTC
explicitly by subtracting one hour. NZERTF `timestamp_local` carries the published offset (-04:00 or -05:00,
daylight saving): it is converted to UTC by subtracting that offset, so the axis has neither a repeated nor a
missing hour. `timestamps` is UTC, datetime64[h], hour-start labels.

Load: kWh per hour = heat_total_W / 1000 (Annex 71) or hp_total_W / 1000 (NZERTF); NA stays NaN (the mask
covers it). Outdoor temperature: NA and sentinels (|value| > 1e6, Y1 down to -2e42) become NaN, then runs of at
most 6 consecutive hours between valid values of the same contiguous segment are interpolated linearly here in
the loader; longer runs stay NaN and are masked. Setpoint per hour: Annex 71 the mean of the seven Tset room
columns (NaN only where all are NaN); NZERTF (S27) 21 C when the outdoor temperature is below 21 C and 24 C
otherwise, in every month (`nzertf_setpoint`; NaN only where the outdoor temperature is NaN, a masked hour). The
months label the hours only (`mode`). Mask (True = unusable hour): Annex 71 excl_any or o5_scope_flag;
NZERTF gap_flag, declared_gap, neg_power_flag or sentinel_flag; and, for both, any NaN left in the load or the
outdoor temperature. Mode: NZERTF by the LOCAL month, 'heating' December to March, 'cooling' June to
September, 'other' otherwise; Annex 71 always 'heating'. Auxiliary load: 0. `segment` numbers the contiguous
runs of the UTC axis (a step other than one hour starts a new one; N2 has two, O5 one).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .splits_public import BLOCK_NAMES, read_case_blocks, read_splits_case, valid_origins

DATASETS = {
    "annex71": "iea-annex71-twin-houses-holzkirchen",
    "nzertf": "nist-nzertf-instrumented-data",
}
CASE_DATASET = {"N2": "annex71", "O5": "annex71", "Y1": "nzertf", "Y2": "nzertf"}
SENTINEL_LIMIT = 1e6
MAX_INTERPOLATED_HOURS = 6
HEATING_MONTHS = (12, 1, 2, 3)
COOLING_MONTHS = (6, 7, 8, 9)
SETPOINT_HEAT, SETPOINT_COOL = 21.0, 24.0
TSET_COLUMNS = tuple(f"Tset_{room}_C" for room in ("bath", "bed", "child1", "child2", "dining", "kitchen", "living"))
NZERTF_MASKS = ("gap_flag", "declared_gap", "neg_power_flag", "sentinel_flag")
CET_OFFSET_HOURS = 1


@dataclass(frozen=True, eq=False)
class PublicCase:
    dataset: str
    case: str
    timestamps: np.ndarray  # datetime64[h], UTC, hour-start labels
    load: np.ndarray  # kWh per hour, NaN where the source is NA
    outdoor: np.ndarray  # degrees Celsius, short gaps interpolated, long gaps NaN
    setpoint: np.ndarray  # degrees Celsius per hour
    mask: np.ndarray  # bool, True = unusable hour
    mode: np.ndarray  # 'heating' | 'cooling' | 'other' per hour
    aux: np.ndarray  # auxiliary load, kWh per hour, 0
    segment: np.ndarray  # int id of the contiguous run of the UTC axis
    blocks: dict  # 'train' | 'validation' | 'test' -> slice over the kept rows
    row_offset: int  # CSV data row (0-based) of local row 0
    csv_rows: int  # data rows of the CSV file
    phase: np.ndarray | None = None  # Annex 71 phase label per hour
    expected_usable: dict | None = None  # block -> usable hours declared by splits.json
    outdoor_interpolated: np.ndarray | None = None  # bool, hours filled by the loader


def _num(text):
    text = text.strip()
    return np.nan if text in ("", "NA", "nan", "NaN") else float(text)


def parse_stamp(text):
    """Text of a timestamp -> datetime64[h] UTC. Naive text is CET (UTC+1); otherwise it carries its offset."""
    text = text.strip().replace(" ", "T")
    if len(text) > 19 and text[19] in "+-":
        local, sign, off = text[:19], (1 if text[19] == "+" else -1), text[20:]
        hours = sign * (int(off[:2]) + int(off[3:5]) / 60)
    else:
        local, hours = text[:19], float(CET_OFFSET_HOURS)
    if hours != int(hours):
        raise ValueError(f"Non-whole-hour offset in {text}")
    return np.datetime64(local[:16], "m").astype("datetime64[h]") - np.timedelta64(int(hours), "h")


def utc_from_cet(texts):
    """Annex 71 timestamp_cet (naive CET = UTC+1, no DST) -> UTC, explicitly."""
    local = np.array([t.strip().replace(" ", "T")[:16] for t in texts], dtype="datetime64[m]").astype("datetime64[h]")
    return local - np.timedelta64(CET_OFFSET_HOURS, "h")


def utc_from_offset(texts):
    """NZERTF timestamp_local with its published offset (daylight saving included) -> UTC."""
    return np.array([parse_stamp(t) for t in texts], dtype="datetime64[h]")


def segment_ids(utc):
    step = np.diff(utc).astype("timedelta64[h]").astype(int)
    return np.concatenate([[0], np.cumsum(step != 1)]).astype(int)


def interpolate_short_gaps(values, segment=None, max_gap=MAX_INTERPOLATED_HOURS):
    """Fill NaN runs of at most `max_gap` hours that have a valid value on both sides inside one segment.

    Returns (filled, filled_flag). Longer runs and runs at a segment edge stay NaN.
    """
    values = np.asarray(values, dtype=float)
    out = values.copy()
    flag = np.zeros(len(values), dtype=bool)
    seg = np.zeros(len(values), dtype=int) if segment is None else np.asarray(segment)
    bad = np.isnan(values)
    i, n = 0, len(values)
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if i > 0 and j < n and seg[i - 1] == seg[j] and (j - i) <= max_gap:
            out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [values[i - 1], values[j]])
            flag[i:j] = True
        i = j
    return out, flag


def nzertf_setpoint(outdoor):
    """NZERTF setpoint per hour (S27): 21 C when the outdoor temperature is below 21 C, 24 C otherwise; NaN where it
    is NaN. The dead band between 21 and 24 C is ignored (declared limit)."""
    te = np.asarray(outdoor, dtype=float)
    return np.where(np.isnan(te), np.nan, np.where(te < SETPOINT_HEAT, SETPOINT_HEAT, SETPOINT_COOL))


def mode_by_local_month(local_months):
    months = np.asarray(local_months)
    mode = np.full(len(months), "other", dtype="<U7")
    mode[np.isin(months, HEATING_MONTHS)] = "heating"
    mode[np.isin(months, COOLING_MONTHS)] = "cooling"
    return mode


def _freeze(*arrays):
    for a in arrays:
        if a is not None:
            a.setflags(write=False)


def _resolve(datasets_root, dataset, case):
    key = {v: k for k, v in DATASETS.items()}.get(dataset, dataset)
    if key not in DATASETS or CASE_DATASET.get(case) != key:
        raise ValueError(f"Case {case} does not belong to dataset {dataset}")
    root = Path(datasets_root) / DATASETS[key]
    return key, root


def load_public_case(datasets_root, dataset, case):
    """`datasets_root` holds the dataset folders; `dataset` is 'annex71' or 'nzertf' (or the folder name)."""
    key, root = _resolve(datasets_root, dataset, case)
    spec = read_splits_case(root / "splits.json", case)
    path = root / "extracted" / Path(spec["file"]).name
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    csv_rows = len(rows)
    first = min(spec["blocks"][b]["row_first"] for b in BLOCK_NAMES)
    last = max(spec["blocks"][b]["row_last"] for b in BLOCK_NAMES)
    kept = rows[first : last + 1]  # the CSV rows outside the blocks (unused tail, O5 main segment, Y1 stamp) are not read on
    annex = key == "annex71"
    stamp_col = "timestamp_cet" if annex else "timestamp_local"
    texts = [r[stamp_col] for r in kept]
    utc = utc_from_cet(texts) if annex else utc_from_offset(texts)
    segment = segment_ids(utc)
    if not annex and segment.max() != 0:
        raise ValueError("The NZERTF UTC axis must have a one-hour step everywhere")
    if len(np.unique(utc)) != len(utc):
        raise ValueError("Duplicate hour on the UTC axis")
    col = lambda name: np.array([_num(r[name]) for r in kept])
    outdoor_raw = col("outdoor_temp_C")
    outdoor_raw[np.abs(outdoor_raw) > SENTINEL_LIMIT] = np.nan
    outdoor, filled = interpolate_short_gaps(outdoor_raw, segment)
    if annex:
        load = col("heat_total_W") / 1000.0
        tset = np.stack([col(c) for c in TSET_COLUMNS])
        allnan = np.isnan(tset).all(axis=0)
        setpoint = np.where(allnan, np.nan, np.nansum(tset, axis=0) / np.maximum((~np.isnan(tset)).sum(axis=0), 1))
        flag = np.zeros(len(kept), dtype=bool)
        for c in ("excl_any", "o5_scope_flag"):
            flag |= col(c) == 1
        mode = np.full(len(kept), "heating", dtype="<U7")
        phase = np.array([r["phase"] for r in kept])
    else:
        load = col("hp_total_W") / 1000.0
        flag = np.zeros(len(kept), dtype=bool)
        for c in NZERTF_MASKS:
            flag |= col(c) == 1
        months = np.array([int(r["timestamp_local"][5:7]) for r in kept])
        mode = mode_by_local_month(months)
        setpoint = nzertf_setpoint(outdoor)
        phase = None
    mask = flag | np.isnan(load) | np.isnan(outdoor)
    blocks, offset, _ = read_case_blocks(spec, utc, csv_rows, lambda t: parse_stamp(t))
    expected = {
        b: spec["blocks"][b].get("usable_after_excl_any", spec["blocks"][b].get("usable_all_masks_clear"))
        for b in BLOCK_NAMES
    }
    aux = np.zeros(len(kept))
    _freeze(utc, load, outdoor, setpoint, mask, mode, aux, segment, filled, phase)
    return PublicCase(
        dataset=key,
        case=case,
        timestamps=utc,
        load=load,
        outdoor=outdoor,
        setpoint=setpoint,
        mask=mask,
        mode=mode,
        aux=aux,
        segment=segment,
        blocks=blocks,
        row_offset=offset,
        csv_rows=csv_rows,
        phase=phase,
        expected_usable=expected,
        outdoor_interpolated=filled,
    )


def describe(case, out=print):
    """Print usable and masked hours per block next to the usable hours splits.json declares; returns the table."""
    table = {}
    out(f"{case.dataset} {case.case}: {len(case.timestamps)} rows kept (CSV rows {case.row_offset}..{case.row_offset + len(case.timestamps) - 1} of {case.csv_rows}), segments {int(case.segment.max()) + 1}")
    for name in BLOCK_NAMES:
        sl = case.blocks[name]
        rows = sl.stop - sl.start
        masked = int(case.mask[sl].sum())
        usable = rows - masked
        declared = (case.expected_usable or {}).get(name)
        table[name] = {"rows": rows, "usable": usable, "masked": masked, "declared_usable": declared}
        flag = "" if declared is None or declared == usable else f"  DIFFERS from splits.json ({declared})"
        out(f"  {name:10s} rows {rows:5d} usable {usable:5d} masked {masked:4d} splits.json usable {declared}{flag}")
    return table


__all__ = ["PublicCase", "load_public_case", "describe", "valid_origins", "interpolate_short_gaps", "utc_from_cet", "utc_from_offset", "mode_by_local_month", "nzertf_setpoint", "segment_ids"]
