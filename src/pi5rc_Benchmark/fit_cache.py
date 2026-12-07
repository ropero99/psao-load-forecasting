"""Disk cache of the stage-1 physics fits (odd/tasks/physics-once.md, S2).

The fit of a group is deterministic across the draws (measured: the identified parameters agree to three
decimals over four seeds), so it is computed once per distinct input and reused. The key covers the series, the
occupancy, the blocks (the training window), the auxiliary consumption and every option of `fit_group`
(eta, prior, damping, weights grid and so on) except the seed. The cache is active only when
PI5RC_FIT_CACHE_DIR is set; without it every call fits, as before.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
from pathlib import Path

import numpy as np

from pi5rc.cop import COP_0
from pi5rc.fit_real import fit_group as _fit_group
from pi5rc.schedule import T_OCC

CACHE_VARIABLE = "PI5RC_FIT_CACHE_DIR"
SEEDED_VARIABLE = "PI5RC_FIT_CACHE_SEEDED"  # "1": the seed is part of the key (fits shared between experiments, never between draws)


def _key(energy, outdoor, occupancy, blocks, auxiliary, options):
    digest = hashlib.sha256()
    for array in (energy, outdoor, occupancy):
        digest.update(np.ascontiguousarray(np.asarray(array)).tobytes())
    digest.update(json.dumps({k: [v.start, v.stop] for k, v in sorted(blocks.items())}).encode())
    digest.update(repr(float(auxiliary)).encode())
    digest.update(json.dumps(options, sort_keys=True, default=repr).encode())
    return digest.hexdigest()[:24]


_SIGNATURE = inspect.signature(_fit_group)


def _resolved_options(options):
    """The options of the fit with the defaults of `fit_group` applied, so that passing a default explicitly (eta=0.0,
    prior=PRIOR_V08) gives the same key as leaving it out."""
    bound = _SIGNATURE.bind(None, None, None, None, auxiliary=0.0, seed=0, **options)
    bound.apply_defaults()
    resolved = {k: v for k, v in bound.arguments.items() if k not in ("energy", "outdoor", "occupancy", "blocks", "auxiliary", "seed")}
    # The physics options added after the first cached fits (heating mode, setpoint, COP): at their defaults they are
    # today's behaviour and stay out of the key, so every key computed before they existed stays valid. A per-hour
    # setpoint is keyed by a digest of its values (json's repr of a long array is truncated).
    if resolved.get("mode") == "abs":
        resolved.pop("mode")
    cop0 = resolved.get("cop0")
    if cop0 is not None and np.ndim(cop0) == 0 and float(cop0) == COP_0:
        resolved.pop("cop0")
    sp = resolved.get("setpoint")
    if sp is None or (np.ndim(sp) == 0 and float(sp) == T_OCC):
        resolved.pop("setpoint", None)
    elif np.ndim(sp) > 0:
        resolved["setpoint"] = hashlib.sha256(np.ascontiguousarray(np.asarray(sp, dtype=float)).tobytes()).hexdigest()
    # The usable-hours mask: absent at the default (None); otherwise a digest of its truth values.
    valid = resolved.pop("valid", None)
    if valid is not None:
        resolved["valid"] = hashlib.sha256(np.ascontiguousarray(np.asarray(valid).astype(bool)).tobytes()).hexdigest()
    return resolved


def cached_fit_group(energy, outdoor, occupancy, blocks, *, auxiliary, seed, **options):
    folder = os.environ.get(CACHE_VARIABLE)
    if not folder:
        return _fit_group(energy, outdoor, occupancy, blocks, auxiliary=auxiliary, seed=seed, **options)
    resolved = _resolved_options(options)
    if os.environ.get(SEEDED_VARIABLE) == "1":
        resolved = {**resolved, "__seed__": int(seed)}
    path = Path(folder) / f"{_key(energy, outdoor, occupancy, blocks, auxiliary, resolved)}.pkl"
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:  # a truncated file from a killed writer: refit
            path.unlink(missing_ok=True)
    fit = _fit_group(energy, outdoor, occupancy, blocks, auxiliary=auxiliary, seed=seed, **options)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(fit))
    os.replace(tmp, path)
    return fit
