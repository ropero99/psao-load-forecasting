"""A public case as a Campaign-compatible, one-group experiment input (odd/tasks/public-level.md, S20, S25, S27).

`to_campaign(case)` returns (campaign, extras). The campaign holds ONE always-conditioned group named 'S' (the load in
kWh per hour, NaN kept in the masked hours), the outdoor temperature with its masked-hour NaN filled linearly (the
physics runs through masked hours and the baselines read the temperature there; the mask, not the filled value,
decides what is scored), the blocks of the case and no splits record. `extras` carries what a campus campaign has no
place for: the per-hour setpoint, the valid array (True = usable), the mode labels, the daily origins per block from
`valid_origins`, the usable hours per block and the physics options.

Physics options: Annex 71 -> mode 'heating', cop0 1, the setpoint of the case (the mean of the seven Tset columns);
NZERTF -> mode 'abs', cop0 1, setpoint 21 C when the outdoor temperature is below 21 C and 24 C otherwise (S27; the
months stay as mode LABELS, so the per-mode score can be reported). o_k = 1 every hour and the auxiliary load is 0
(declared_inputs does that for a group of the always-conditioned regime).

Local clock: `extras["local_timestamps"]` (datetime64[h] wall clock) and `extras["local_hour"]` (0 to 23): Annex 71 CET
(UTC+1), NZERTF US Eastern with its daylight-saving changes (`local_clock`). The corrector of E7 reads its hour-of-day
features from them; the axis of the campaign stays UTC.
"""

from __future__ import annotations

import numpy as np

from .data_loader import Campaign
from .data_public import nzertf_setpoint
from .splits_public import BLOCK_NAMES, valid_origins

GROUP = "S"
EVALUATION_BLOCKS = ("validation", "test")


def _fill_linear(values):
    """Finite copy: NaN hours linearly interpolated between the finite ones (the nearest beyond an edge)."""
    v = np.asarray(values, dtype=float)
    bad = np.isnan(v)
    if not bad.any():
        return v.copy()
    good = np.flatnonzero(~bad)
    if good.size == 0:
        raise ValueError("the series has no finite hour")
    out = v.copy()
    out[bad] = np.interp(np.flatnonzero(bad), good, v[good])
    return out


def _nth_sunday(year, month, n):
    """The n-th Sunday of a month as a datetime64[D]."""
    first = np.datetime64(f"{year}-{month:02d}-01", "D")
    weekday = (first.astype(int) + 3) % 7  # Monday = 0
    return first + np.timedelta64((6 - weekday) % 7 + 7 * (n - 1), "D")


def local_clock(utc, dataset):
    """Wall-clock time (datetime64[h]) of the case at each UTC hour: Annex 71 CET = UTC+1 all year (the files carry naive
    CET without daylight saving); NZERTF US Eastern, UTC-5 in standard time and UTC-4 from the second Sunday of March
    02:00 local (07:00 UTC) to the first Sunday of November 02:00 local daylight time (06:00 UTC), the rule of 2007 on
    and the offsets the file publishes."""
    utc = np.asarray(utc).astype("datetime64[h]")
    if dataset != "nzertf":
        return utc + np.timedelta64(1, "h")
    offset = np.full(len(utc), -5, dtype=int)
    years = np.unique(utc.astype("datetime64[Y]").astype(int) + 1970)
    for year in years:
        start = _nth_sunday(int(year), 3, 2).astype("datetime64[h]") + np.timedelta64(7, "h")
        stop = _nth_sunday(int(year), 11, 1).astype("datetime64[h]") + np.timedelta64(6, "h")
        offset[(utc >= start) & (utc < stop)] = -4
    return utc + offset.astype("timedelta64[h]")


def to_campaign(case):
    """(campaign, extras) of a loaded public case (`data_public.PublicCase`). Nothing in `case` is modified."""
    nzertf = case.dataset == "nzertf"
    n = len(case.timestamps)
    outdoor = _fill_linear(case.outdoor)
    source = np.where(np.isnan(case.outdoor), "filled", np.where(
        case.outdoor_interpolated if case.outdoor_interpolated is not None else np.zeros(n, dtype=bool), "interpolated", "measured"))
    setpoint = nzertf_setpoint(outdoor) if nzertf else _fill_linear(case.setpoint)
    valid = ~np.asarray(case.mask, dtype=bool)
    load = np.array(case.load, dtype=float)  # a copy: the case arrays are frozen
    campaign = Campaign(
        timestamps=np.array(case.timestamps), groups={GROUP: load}, outdoor=outdoor, outdoor_source=source,
        blocks=dict(case.blocks), splits={},
    )
    origins, records = {}, {}
    for block in EVALUATION_BLOCKS:
        origins[block], records[block] = valid_origins(case, block)
    usable = {b: int(valid[case.blocks[b]].sum()) for b in BLOCK_NAMES}
    local = local_clock(case.timestamps, case.dataset)
    extras = {
        "dataset": case.dataset,
        "case": case.case,
        "groups": (GROUP,),
        "setpoint": setpoint,
        "valid": valid,
        "mode_labels": np.array(case.mode),
        "local_timestamps": local,
        "local_hour": (local - local.astype("datetime64[D]").astype("datetime64[h]")).astype(int),
        "by_mode": nzertf,
        "origins": origins,
        "origin_records": records,
        "usable_hours": usable,
        "physics": {"mode": "abs" if nzertf else "heating", "cop0": 1.0},
    }
    return campaign, extras


__all__ = ["GROUP", "local_clock", "to_campaign"]
