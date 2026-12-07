"""Residual correction: bound, gate, equivalence with the numpy reference, reproducibility, no leakage."""

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc.corrector import apply_corrector, fit_group_corrector, train_corrector
from pi5rc.corrector_ref import (
    BETA,
    COLUMNS,
    CONTINUOUS,
    apply_scaler,
    bound,
    bounded_correction,
    corrector_loss,
    fit_scaler,
    gate,
    huber,
    robust_sd,
)

N = 1500
BLOCKS = {"train": slice(0, 1000), "validation": slice(1000, 1250), "test": slice(1250, 1500)}


def data(seed=0, structured=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, len(COLUMNS)))
    x[:, 0] = (rng.random(N) > 0.5).astype(float)
    physics = np.full(N, 10.0)
    signal = 1.5 * np.tanh(x[:, 5] + 0.5 * x[:, 9]) * x[:, 0] if structured else 0.0
    measured = physics + signal + rng.normal(0, 0.1, N)
    return x, physics, measured


def test_corrector_matches_reference():
    x, physics, measured = data()
    scaler = fit_scaler(x[BLOCKS["train"]])
    xs = apply_scaler(x, scaler)
    s = bound(measured[BLOCKS["train"]].mean())
    weights, _ = train_corrector(xs[BLOCKS["train"]], (measured - physics)[BLOCKS["train"]], xs[BLOCKS["validation"]], (measured - physics)[BLOCKS["validation"]], s=s, delta=0.5, seed=1, max_epochs=40)
    import torch

    dtype = torch.float64
    net = torch.nn.Sequential(
        torch.nn.Linear(len(COLUMNS), 16, dtype=dtype), torch.nn.Tanh(),
        torch.nn.Linear(16, 16, dtype=dtype), torch.nn.Tanh(), torch.nn.Linear(16, 1, dtype=dtype),
    )
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    for layer, (w, b) in zip(layers, weights):
        layer.weight.data = torch.as_tensor(w.T.copy())
        layer.bias.data = torch.as_tensor(b.copy())
    out_torch = (s * torch.tanh(net(torch.as_tensor(xs, dtype=dtype))[:, 0])).detach().numpy()
    np.testing.assert_allclose(out_torch, bounded_correction(weights, xs, s), atol=1e-10)


def test_corrector_bound():
    rng = np.random.default_rng(0)
    weights = [(rng.normal(size=(12, 16)) * 50, rng.normal(size=16)), (rng.normal(size=(16, 16)) * 50, rng.normal(size=16)), (rng.normal(size=(16, 1)) * 50, rng.normal(size=1))]
    x = rng.normal(size=(500, 12)) * 10
    s = bound(8.0)
    assert np.max(np.abs(bounded_correction(weights, x, s))) <= s + 1e-12
    assert abs(s - BETA * 8.0) < 1e-12
    with pytest.raises(ValueError):
        bound(0.0)


def test_corrector_gate():
    x, physics, measured = data(structured=True)
    kept = fit_group_corrector(physics, measured, x, BLOCKS, seed=42, max_epochs=300)
    assert kept["kept"] and kept["nrmse_physics_validation"] - kept["nrmse_hybrid_validation"] > 1.0
    hybrid = apply_corrector(kept, x, physics)
    assert np.mean(np.abs(hybrid[BLOCKS["test"]] - measured[BLOCKS["test"]])) < np.mean(np.abs(physics[BLOCKS["test"]] - measured[BLOCKS["test"]]))
    xn, pn, mn = data(seed=5, structured=False)
    dropped = fit_group_corrector(pn, mn, xn, BLOCKS, seed=42, max_epochs=150)
    assert not dropped["kept"]
    np.testing.assert_array_equal(apply_corrector(dropped, xn, pn), pn)
    assert gate(5.0, 3.9) and not gate(5.0, 4.1) and not gate(5.0, 5.2)


def test_corrector_reproducible():
    x, physics, measured = data()
    a = fit_group_corrector(physics, measured, x, BLOCKS, seed=7, max_epochs=60)
    b = fit_group_corrector(physics, measured, x, BLOCKS, seed=7, max_epochs=60)
    for (wa, ba), (wb, bb) in zip(a["weights"], b["weights"]):
        np.testing.assert_array_equal(wa, wb)
        np.testing.assert_array_equal(ba, bb)
    history = a["history"]["history"]
    assert history[-1][0] < history[0][0]


def test_corrector_scaler_uses_the_training_block_only():
    x, _physics, _measured = data()
    before = fit_scaler(x[BLOCKS["train"]])
    changed = x.copy()
    changed[1000:] *= 99
    after = fit_scaler(changed[BLOCKS["train"]])
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert len(before[0]) == len(CONTINUOUS)


def test_corrector_huber():
    r = np.array([0.0, 1.0, -1.0, 10.0, -10.0])
    assert abs(float(huber(np.array([0.5]), 1.0)[0]) - 0.125) < 1e-12
    assert abs(float(huber(np.array([3.0]), 1.0)[0]) - 2.5) < 1e-12
    assert robust_sd(np.arange(101.0)) > 0
    w = [(np.zeros((12, 16)), np.zeros(16)), (np.zeros((16, 16)), np.zeros(16)), (np.zeros((16, 1)), np.zeros(1))]
    assert abs(corrector_loss(w, np.zeros((4, 12)), r[:4], 1.0, 1.0, gamma=0.0) - float(np.mean(huber(r[:4], 1.0)))) < 1e-12


def test_corrector_inputs_exogenous():
    """The twelve inputs are built from the outdoor temperature, the schedule, the calendar and the frozen physics only (A7)."""
    import inspect

    from pi5rc.corrector_ref import build_features

    assert set(inspect.signature(build_features).parameters) == {"timestamps", "outdoor", "occupancy", "physics"}
    n = 96
    stamps = np.arange(np.datetime64("2025-03-03T00"), np.datetime64("2025-03-03T00") + np.timedelta64(n, "h"))
    rng = np.random.default_rng(1)
    outdoor, occ = rng.normal(20, 3, n), (rng.random(n) > 0.5).astype(float)
    physics = {"energy": rng.random(n), "load": rng.random(n), "state": rng.random(n + 1)}
    base = build_features(stamps, outdoor, occ, physics)
    assert base.shape == (n, len(COLUMNS))
    later = outdoor.copy()
    later[60:] += 10.0  # a future hour must not reach an earlier row
    np.testing.assert_allclose(build_features(stamps, later, occ, physics)[:60], base[:60])
