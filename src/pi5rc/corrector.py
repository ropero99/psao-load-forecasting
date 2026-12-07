"""Residual correction in PyTorch, Eqs. (24)-(25) of r15 (stage 2, physics frozen).

A small MLP (2 hidden layers of 16 tanh units, one output) per group; the correction is s tanh(g(x))
with s = beta times the mean training energy, so it can never exceed that fraction of the typical load.
It is trained on the training block only with a Huber loss on the error in kWh plus a weight penalty,
stopped early on the validation block, and kept only if it lowers the validation NRMSE of the physics
by more than the declared tolerance; otherwise the forecast is the physics alone.

torch is imported only here. float64 is used so the forward pass equals the numpy reference to round-off.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Residual correction"],
    "equations": ["24", "25"],
    "assumptions": ["A7"],
    "invariants": ["corrector_bound", "corrector_gate", "corrector_matches_reference", "corrector_reproducible"],
}

import numpy as np

from .corrector_ref import (
    BETA,
    GATE_TOLERANCE,
    HIDDEN,
    HUBER_FACTOR,
    WEIGHT_DECAY,
    apply_scaler,
    bound,
    bounded_correction,
    fit_scaler,
    gate,
    nrmse,
    robust_sd,
)


def _torch():
    import torch

    return torch


def train_corrector(
    x_train, target_train, x_val, target_val, *, s, delta, seed, hidden=HIDDEN, gamma=WEIGHT_DECAY,
    learning_rate=1e-2, max_epochs=400, patience=30,
):
    """Fit g on the training block; the target is measured minus physics energy (kWh).

    Early stopping uses the validation Huber loss without the weight penalty. Returns the weights as
    a list of (W, b) numpy arrays (W of shape (inputs, outputs)) and a small history.
    """
    torch = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dtype = torch.float64
    sizes = [np.asarray(x_train).shape[1], *hidden, 1]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers.append(torch.nn.Linear(a, b, dtype=dtype))
        layers.append(torch.nn.Tanh())
    net = torch.nn.Sequential(*layers[:-1])
    xt, yt = (torch.as_tensor(np.asarray(a), dtype=dtype) for a in (x_train, target_train))
    xv, yv = (torch.as_tensor(np.asarray(a), dtype=dtype) for a in (x_val, target_val))
    optimiser = torch.optim.Adam(net.parameters(), lr=learning_rate)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(max_epochs):
        optimiser.zero_grad()
        correction = s * torch.tanh(net(xt)[:, 0])
        data = torch.nn.functional.huber_loss(correction, yt, delta=delta)
        penalty = sum((p**2).sum() for p in net.parameters())
        loss = data + gamma * penalty
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            val = float(torch.nn.functional.huber_loss(s * torch.tanh(net(xv)[:, 0]), yv, delta=delta))
        history.append((float(loss.detach()), val))
        if val < best - 1e-12:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    weights = []
    for module in net:
        if isinstance(module, torch.nn.Linear):
            weights.append((module.weight.detach().numpy().T.copy(), module.bias.detach().numpy().copy()))
    return weights, {"epochs": len(history), "best_validation_huber": best, "history": history}


def fit_group_corrector(
    physics_energy, measured, features, blocks, *, seed, beta=BETA, tolerance=GATE_TOLERANCE,
    **train_kwargs,
):
    """Train, gate and report the correction of one group.

    `physics_energy`, `measured` and `features` cover the whole hourly series; the physical parameters
    are frozen upstream. Only the training block drives the fit and the scaler; the validation block
    stops the training and decides the gate; the test block is never read here.
    """
    train, val = blocks["train"], blocks["validation"]
    physics, measured = np.asarray(physics_energy, float), np.asarray(measured, float)
    residual = measured - physics
    s = bound(measured[train].mean(), beta)
    sd = robust_sd(residual[train])
    delta = HUBER_FACTOR * (sd if sd > 0 else max(float(np.std(residual[train])), 1e-6))
    scaler = fit_scaler(features[train])
    x = apply_scaler(features, scaler)
    weights, history = train_corrector(
        x[train], residual[train], x[val], residual[val], s=s, delta=delta, seed=seed, **train_kwargs
    )
    hybrid_val = physics[val] + bounded_correction(weights, x[val], s)
    nrmse_physics, nrmse_hybrid = nrmse(physics[val], measured[val]), nrmse(hybrid_val, measured[val])
    return {
        "kept": gate(nrmse_physics, nrmse_hybrid, tolerance),
        "weights": weights,
        "scaler": scaler,
        "s": s,
        "delta": delta,
        "nrmse_physics_validation": nrmse_physics,
        "nrmse_hybrid_validation": nrmse_hybrid,
        "tolerance": tolerance,
        "history": history,
        "seed": seed,
    }


def apply_corrector(result, features, physics_energy):
    """The forecast of the hybrid: physics plus the bounded correction when the gate kept it, else the physics."""
    physics = np.asarray(physics_energy, float)
    if not result["kept"]:
        return physics
    x = apply_scaler(features, result["scaler"])
    return physics + bounded_correction(result["weights"], x, result["s"])
