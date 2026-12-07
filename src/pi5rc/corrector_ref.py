"""Numpy reference of the residual correction, Eqs. (24)-(25) of r15, and its exogenous inputs.

This module needs no torch. It defines what the corrector reads, the bound, the Huber loss, the
validation gate and a numpy forward pass of the small MLP; the PyTorch module is tested against it.

Inputs of the correction at hour k (r15, 'Residual correction'): the schedule o_k, the hour of the day
and the day of the week as sine and cosine, the outdoor temperature at the hour and at the three
preceding hours, and the outputs of the frozen physics for the same hour (energy, mass temperature,
load). The mode of the physics is o_k itself. No lagged consumption, no other circuit, no indoor
temperature enters.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Residual correction", "Declared assumptions"],
    "equations": ["24", "25"],
    "assumptions": ["A7"],
    "invariants": ["corrector_inputs_exogenous", "corrector_bound", "corrector_gate", "corrector_huber"],
}

import numpy as np

LAGS = 3
BETA = 0.25  # bound as a fraction of the mean hourly training energy (protocol v08)
GATE_TOLERANCE = 1.0  # percentage points of NRMSE (protocol v08)
HUBER_FACTOR = 1.345  # times the robust standard deviation of the physics-alone training residual
WEIGHT_DECAY = 1e-4
HIDDEN = (16, 16)
COLUMNS = (
    "o_k", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "outdoor_0", "outdoor_1", "outdoor_2", "outdoor_3",
    "physics_energy", "physics_mass_temperature", "physics_load",
)
CONTINUOUS = tuple(range(5, 12))  # standardised with training statistics; the first five are not


def build_features(timestamps, outdoor, occupancy, physics):
    """The 12 exogenous inputs per hour. `physics` holds the frozen physics over the same hours:
    energy, load (both length n) and state (length n + 1, of which the first n are the hour-start states)."""
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    outdoor = np.asarray(outdoor, dtype=float)
    occupancy = np.asarray(occupancy, dtype=float)
    n = outdoor.size
    if not (stamps.size == occupancy.size == n):
        raise ValueError("Timestamps, outdoor temperature and occupancy must share one hourly axis")
    day = stamps.astype("datetime64[D]")
    hour = (stamps - day.astype("datetime64[h]")).astype(float)
    weekday = ((day.astype(int) + 3) % 7).astype(float)
    lagged = [np.r_[np.full(k, outdoor[0]), outdoor[: n - k]] for k in range(LAGS + 1)]
    return np.column_stack([
        occupancy,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        *lagged,
        np.asarray(physics["energy"], dtype=float),
        np.asarray(physics["state"], dtype=float)[:-1],
        np.asarray(physics["load"], dtype=float),
    ])


def fit_scaler(features_train):
    """Mean and standard deviation of the continuous columns, from the TRAINING block only."""
    x = np.asarray(features_train, dtype=float)
    mean = x[:, CONTINUOUS].mean(axis=0)
    std = x[:, CONTINUOUS].std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return mean, std


def apply_scaler(features, scaler):
    x = np.array(features, dtype=float, copy=True)
    mean, std = scaler
    x[:, CONTINUOUS] = (x[:, CONTINUOUS] - mean) / std
    return x


def bound(mean_training_energy, beta=BETA):
    """s = beta times the mean hourly energy of the group on the training block (Eq. 24)."""
    if mean_training_energy <= 0 or beta <= 0:
        raise ValueError("The mean training energy and beta must be positive")
    return beta * float(mean_training_energy)


def robust_sd(residual):
    """1.4826 times the median absolute deviation of the physics-alone training residual."""
    r = np.asarray(residual, dtype=float)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def huber(residual, delta):
    r = np.abs(np.asarray(residual, dtype=float))
    return np.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta))


def mlp_forward(weights, x):
    """Forward pass of the MLP with tanh hidden layers: weights is a list of (W, b), W of shape
    (inputs, outputs); the last layer is linear with one output."""
    h = np.asarray(x, dtype=float)
    for w, b in weights[:-1]:
        h = np.tanh(h @ w + b)
    w, b = weights[-1]
    return (h @ w + b)[:, 0]


def bounded_correction(weights, x, s):
    """s tanh(g(x)): the correction of Eq. (24), never above s in magnitude."""
    return s * np.tanh(mlp_forward(weights, x))


def corrector_loss(weights, x, residual, s, delta, gamma=WEIGHT_DECAY):
    """Eq. (25): mean Huber error of the corrected energy plus a penalty on the weights. `residual` is
    measured minus physics energy, so the corrected error is residual - correction."""
    err = np.asarray(residual, dtype=float) - bounded_correction(weights, x, s)
    penalty = sum(float(np.sum(w**2) + np.sum(b**2)) for w, b in weights)
    return float(np.mean(huber(err, delta)) + gamma * penalty)


def gate(nrmse_physics, nrmse_hybrid, tolerance=GATE_TOLERANCE):
    """Keep the correction only if it lowers the validation NRMSE of the physics by more than the tolerance
    (percentage points, absolute)."""
    return bool((nrmse_physics - nrmse_hybrid) > tolerance)


def nrmse(pred, meas):
    """One hundred times RMSE divided by the mean measured energy."""
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    return float(100 * np.sqrt(np.mean((pred - meas) ** 2)) / meas.mean())
