"""Blocks and daily forecast origins of the public cases (Annex 71 N2, O5 and NZERTF Y1, Y2).

The blocks are read from each dataset's own splits.json by CSV row index (`row_first`, `row_last`, bounds
inclusive) and checked against the CSV length and the timestamps `start` and `end`. This module does not touch
`splits.py`, whose campus sizes stay hard-asserted there.

Re-indexing. A case keeps the CSV rows from the first block's `row_first` to the last block's `row_last`
(inclusive); every row index is shifted by that first row, so the first train row is local row 0. For O5 the
shift is 1998 (rows 1998 to 2901, the extended segment: the 1998 main-segment rows belong to no block), for N2
it is 0 (rows 0 to 2901, the unused tail dropped from 2902 on), for Y1 it is 0 (rows 0 to 8759, the closing
stamp row 8760 dropped) and for Y2 it is 0 (all 8760 rows). Nothing inside that span is ever deleted.

Origin rule (operator, 2026-11-22). A daily origin every `horizon` hours aligned to the block's first row; the
origin is the first hour it forecasts. It is valid when its `context` hours before it lie inside ONE contiguous
segment of the case (they may reach back into the previous block, never across a gap in the time axis and never
before the first row) and its `horizon` target hours hold no masked hour.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BLOCK_NAMES = ("train", "validation", "test")
DROP_REASONS = ("context_before_case_start", "context_crosses_segment_gap", "masked_target")


def read_splits_case(path, case):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if case not in data["cases"]:
        raise ValueError(f"splits.json has no case {case}")
    return data["cases"][case]


def read_case_blocks(spec, utc, csv_rows, stamp_to_utc):
    """Blocks of one case from its splits.json entry `spec`.

    `utc` is the UTC axis (datetime64[h]) of the kept rows, starting at CSV row `offset`; `csv_rows` is the
    number of data rows of the CSV; `stamp_to_utc` maps a `start` / `end` text of splits.json to datetime64[h].
    Returns (blocks, offset, last_csv_row): blocks maps each name to a slice over the kept rows.
    """
    blocks = spec["blocks"]
    first = min(blocks[name]["row_first"] for name in BLOCK_NAMES)
    last = max(blocks[name]["row_last"] for name in BLOCK_NAMES)
    if last >= csv_rows:
        raise ValueError(f"Block rows reach {last} but the CSV has {csv_rows} rows")
    if "total_rows" in spec and spec["total_rows"] != csv_rows:
        raise ValueError(f"splits.json declares {spec['total_rows']} CSV rows, the file has {csv_rows}")
    if "total_rows_in_blocks" in spec and spec["total_rows_in_blocks"] != last - first + 1:
        raise ValueError("total_rows_in_blocks differs from the span of the blocks")
    if len(utc) != last - first + 1:
        raise ValueError("The kept UTC axis does not cover the blocks")
    out = {}
    previous = None
    for name in BLOCK_NAMES:
        b = blocks[name]
        n = b["row_last"] - b["row_first"] + 1
        if n != b["rows"]:
            raise ValueError(f"Block {name}: row_first and row_last give {n} rows, splits.json says {b['rows']}")
        i, j = b["row_first"] - first, b["row_last"] - first + 1
        if utc[i] != stamp_to_utc(b["start"]) or utc[j - 1] != stamp_to_utc(b["end"]):
            raise ValueError(f"Block {name}: timestamps differ from start {b['start']} and end {b['end']}")
        if previous is not None and i < previous:
            raise ValueError("The blocks must be in time order and not overlap")
        previous = j
        out[name] = slice(int(i), int(j))
    return out, first, last


def case_blocks(case):
    """The train, validation and test slices of a loaded public case (local row indices)."""
    return dict(case.blocks)


def valid_origins(case, block, horizon=24, context=168):
    """Valid daily origins of `block` (local row indices of the first forecast hour) and a record of the drops.

    Returns (origins, record). record = {"block", "horizon", "context", "candidates", "valid",
    "dropped": {reason: count}, "dropped_origins": [(origin, reason)], "tail_hours"}; the candidates are the
    aligned origins whose whole target lies inside the block, `tail_hours` the partial day left at its end.
    """
    sl = case.blocks[block]
    seg = np.asarray(case.segment)
    mask = np.asarray(case.mask, dtype=bool)
    rows = sl.stop - sl.start
    candidates = list(range(sl.start, sl.stop - horizon + 1, horizon))
    kept, dropped, why = [], {r: 0 for r in DROP_REASONS}, []
    for o in candidates:
        if o - context < 0:
            reason = "context_before_case_start"
        elif np.any(seg[o - context : o + horizon] != seg[o - 1]):
            reason = "context_crosses_segment_gap"
        elif mask[o : o + horizon].any():
            reason = "masked_target"
        else:
            kept.append(o)
            continue
        dropped[reason] += 1
        why.append((o, reason))
    record = {
        "block": block,
        "horizon": horizon,
        "context": context,
        "candidates": len(candidates),
        "valid": len(kept),
        "dropped": dropped,
        "dropped_origins": why,
        "tail_hours": rows - len(candidates) * horizon,
    }
    return np.array(kept, dtype=int), record
