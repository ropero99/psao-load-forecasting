"""Cache of the deterministic physics fits (odd/tasks/physics-once.md, S2)."""

import numpy as np

from pi5rc_Benchmark import fit_cache
from pi5rc_Benchmark.fit_cache import cached_fit_group

BLOCKS = {"train": slice(0, 100), "validation": slice(100, 130), "test": slice(130, 160)}
CALLS = []


def _fake(energy, outdoor, occupancy, blocks, *, auxiliary, seed, **kw):
    CALLS.append((seed, kw))
    return {"theta": np.array([float(np.sum(energy)), float(seed)]), "kw": dict(kw)}


def _args(scale=1.0):
    n = 160
    return (np.arange(n, dtype=float) * scale, np.linspace(20, 30, n), np.ones(n, dtype=int), BLOCKS)


def test_a_second_draw_with_another_seed_reuses_the_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    a = cached_fit_group(*_args(), auxiliary=0.1, seed=1, eta=0.1)
    b = cached_fit_group(*_args(), auxiliary=0.1, seed=2, eta=0.1)
    assert len(CALLS) == 1 and np.array_equal(a["theta"], b["theta"])  # the seed is not part of the key


def test_anything_that_defines_the_fit_changes_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, eta=0.0)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, eta=0.1)  # another weight
    cached_fit_group(*_args(2.0), auxiliary=0.1, seed=1, eta=0.0)  # other data
    cached_fit_group(*_args(), auxiliary=0.2, seed=1, eta=0.0)  # other auxiliary consumption
    other = {**BLOCKS, "train": slice(0, 80)}
    cached_fit_group(_args()[0], _args()[1], _args()[2], other, auxiliary=0.1, seed=1, eta=0.0)  # another training window
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, eta=0.0, single_damping=True)
    assert len(CALLS) == 6


def test_without_the_variable_every_call_fits(monkeypatch):
    monkeypatch.delenv("PI5RC_FIT_CACHE_DIR", raising=False)
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    assert len(CALLS) == 2


def test_an_explicit_default_gives_the_same_key_as_leaving_it_out(tmp_path, monkeypatch):
    from pi5rc.loss_prior import PRIOR_V08

    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(fit_cache, "_fit_group", lambda *a, **k: calls.append(1) or {"theta": np.zeros(2)})
    monkeypatch.setattr(fit_cache, "_SIGNATURE", __import__("inspect").signature(__import__("pi5rc.fit_real", fromlist=["fit_group"]).fit_group))
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=2, eta=0.0, prior=PRIOR_V08, single_damping=False)  # the defaults, spelled out
    assert len(calls) == 1
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, eta=0.1)
    assert len(calls) == 2


def test_with_the_seeded_variable_the_seed_is_part_of_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PI5RC_FIT_CACHE_SEEDED", "1")
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)  # the same draw in another experiment: shared
    cached_fit_group(*_args(), auxiliary=0.1, seed=2)  # another draw: its own fit
    assert len(CALLS) == 2


def test_new_physics_options_at_their_defaults_keep_the_old_key(tmp_path, monkeypatch):
    """mode='abs', setpoint=None (or T_OCC) and cop0=COP_0 are today's behaviour: the key is the one from before they existed."""
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    resolved = fit_cache._resolved_options({})
    assert not {"mode", "setpoint", "cop0"} & set(resolved)
    assert fit_cache._resolved_options({"mode": "abs", "setpoint": 24.0, "cop0": 3.0}) == resolved
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="abs", setpoint=None, cop0=3.0)
    assert len(CALLS) == 1


def test_non_default_physics_options_change_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating")
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=21.0)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=22.0)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, cop0=1.0)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=np.full(160, 21.0))
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=np.full(160, 21.5))
    assert len(CALLS) == 7
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=np.full(160, 21.5))
    assert len(CALLS) == 7  # an array setpoint is keyed by its values, not by a truncated repr


def test_a_long_array_setpoint_differing_in_one_middle_value_changes_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    a = np.full(5000, 21.0)
    b = a.copy()
    b[2500] = 20.0
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=a)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, mode="heating", setpoint=b)
    assert len(CALLS) == 2


def test_valid_none_or_absent_keeps_the_old_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    resolved = fit_cache._resolved_options({})
    assert "valid" not in resolved and fit_cache._resolved_options({"valid": None}) == resolved
    CALLS.clear()
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, valid=None)
    assert len(CALLS) == 1


def test_valid_is_part_of_the_key_by_its_values(tmp_path, monkeypatch):
    monkeypatch.setenv("PI5RC_FIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fit_cache, "_fit_group", _fake)
    CALLS.clear()
    a = np.ones(160, dtype=bool)
    b = a.copy()
    b[80] = False
    cached_fit_group(*_args(), auxiliary=0.1, seed=1)
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, valid=a)  # an all-True array is given: its own key
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, valid=b)
    assert len(CALLS) == 3
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, valid=b.copy())  # same values, another object: shared
    cached_fit_group(*_args(), auxiliary=0.1, seed=1, valid=b.astype(int))  # same truth values: shared
    assert len(CALLS) == 3
    resolved = fit_cache._resolved_options({"valid": b})
    assert isinstance(resolved["valid"], str) and len(resolved["valid"]) == 64  # a SHA-256 hex digest
