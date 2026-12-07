"""Arm five of E7 (protocol v09), outside the H5 family: a data-only MLP.

The same two hidden layers of 16 tanh units, the same inputs without the physics columns, the same Huber
loss and weight penalty, but the output is unbounded and starts from the training mean (the network learns
the deviation from that mean). Trained on the training block only, stopped early on the validation block.
"""

from __future__ import annotations

import numpy as np

from .baselines import causal_series, fill_masked_load
from pi5rc.corrector_ref import HIDDEN, HUBER_FACTOR, WEIGHT_DECAY, apply_scaler, fit_scaler, robust_sd


def fit_mlp_data_only(measured, features, blocks, *, seed, max_epochs=400, patience=30, learning_rate=1e-2):
    import torch

    train, val = blocks["train"], blocks["validation"]
    measured, features = np.asarray(measured, float), np.asarray(features, float)
    mean = float(measured[train].mean())
    residual = measured - mean
    sd = robust_sd(residual[train])
    delta = HUBER_FACTOR * (sd if sd > 0 else max(float(np.std(residual[train])), 1e-6))
    scaler = fit_scaler(features[train])
    x = apply_scaler(features, scaler)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dtype = torch.float64
    sizes = [x.shape[1], *HIDDEN, 1]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b, dtype=dtype), torch.nn.Tanh()]
    net = torch.nn.Sequential(*layers[:-1])  # linear output: unbounded
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()  # starts from the training mean
    xt, yt, xv, yv = (torch.as_tensor(a, dtype=dtype) for a in (x[train], residual[train], x[val], residual[val]))
    optimiser = torch.optim.Adam(net.parameters(), lr=learning_rate)
    best, best_state, wait = np.inf, {k: v.clone() for k, v in net.state_dict().items()}, 0
    for _ in range(max_epochs):
        optimiser.zero_grad()
        loss = torch.nn.functional.huber_loss(net(xt)[:, 0], yt, delta=delta) + WEIGHT_DECAY * sum((p**2).sum() for p in net.parameters())
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            value = float(torch.nn.functional.huber_loss(net(xv)[:, 0], yv, delta=delta))
        if value < best - 1e-12:
            best, wait = value, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, torch.nn.Linear)]
    return {"weights": weights, "scaler": scaler, "mean": mean, "best_validation_huber": best}


def predict_mlp_data_only(model, features):
    h = apply_scaler(np.asarray(features, float), model["scaler"])
    layers = model["weights"]
    for w, b in layers[:-1]:
        h = np.tanh(h @ w + b)
    w, b = layers[-1]
    return model["mean"] + (h @ w + b)[:, 0]


# --- Simple data-only MLP arm of E1 and E2 (protocol v11, S13) ---------------------------------------------------
#
# Inputs, exactly what the black-box arms of this code receive and no more. LightGBM reads lagged consumption
# (the last values, the same hour yesterday and last week, the 24 h mean: all inside the 168 h context), the
# outdoor temperature at the target hour and at the anchor, and a calendar encoding; DLinear reads the 168 h of
# consumption only and no temperature or calendar. The arm receives the 168 h of consumption before the first
# target hour and the outdoor temperature over the horizon (1 value at one step, 24 at day ahead): no calendar
# encoding, no schedule indicator o_k (DLinear lacks them, so the protocol grants them to nobody), no physics
# output, no other circuit. Output: 1 unit (one step) or 24 units (day ahead), Huber loss, weight decay,
# training-block normalisation, early stopping on the validation block, fixed architecture, no search.

SIMPLE_CONTEXT = 168
SIMPLE_HORIZON = 24
SIMPLE_MODES = ("one_step", "day_ahead")


def trainable_parameter_count(n_inputs, n_outputs):
    """Weights and biases of the 2x16 network: the number reported beside the physics arm's identified parameters."""
    sizes = [int(n_inputs), *HIDDEN, int(n_outputs)]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def _check_mode(mode):
    if mode not in SIMPLE_MODES:
        raise ValueError(f"mode must be one of {SIMPLE_MODES}")


def mlp_simple_inputs(series, outdoor, targets, mode):
    """Input rows of the arm. `targets` are the target hours (mode 'one_step': the 168 h of consumption before
    each one and its outdoor temperature) or the origins (mode 'day_ahead': the 168 h before the origin and the
    outdoor temperature of its 24 forecast hours)."""
    _check_mode(mode)
    s, te = np.asarray(series, float), np.asarray(outdoor, float)
    t = np.asarray(targets, dtype=int)
    lags = s[t[:, None] + np.arange(-SIMPLE_CONTEXT, 0)[None, :]]
    temperature = te[t][:, None] if mode == "one_step" else te[t[:, None] + np.arange(SIMPLE_HORIZON)[None, :]]
    return np.hstack([lags, temperature])


def fit_mlp_data_only_windows(x_train, y_train, x_val, y_val, *, seed, max_epochs=400, patience=30, learning_rate=1e-2):
    """Windowed multi-output variant of fit_mlp_data_only: rows of inputs and `n_outputs` targets per row. The
    network learns the deviation from the training mean of each output; inputs are standardised with the
    training rows only; the Huber threshold is 1.345 times the MAD-based sd of the training-mean residual."""
    import torch

    x_train, x_val = np.asarray(x_train, float), np.asarray(x_val, float)
    y_train, y_val = np.asarray(y_train, float), np.asarray(y_val, float)
    mean = y_train.mean(axis=0)
    residual = y_train - mean
    sd = robust_sd(residual.ravel())
    delta = HUBER_FACTOR * (sd if sd > 0 else max(float(np.std(residual)), 1e-6))
    centre = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scaler = (centre, np.where(scale > 0, scale, 1.0))
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dtype = torch.float64
    sizes = [x_train.shape[1], *HIDDEN, y_train.shape[1]]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b, dtype=dtype), torch.nn.Tanh()]
    net = torch.nn.Sequential(*layers[:-1])
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    xt, yt = torch.as_tensor((x_train - scaler[0]) / scaler[1], dtype=dtype), torch.as_tensor(residual, dtype=dtype)
    xv, yv = torch.as_tensor((x_val - scaler[0]) / scaler[1], dtype=dtype), torch.as_tensor(y_val - mean, dtype=dtype)
    optimiser = torch.optim.Adam(net.parameters(), lr=learning_rate)
    best, best_state, wait = np.inf, {k: v.clone() for k, v in net.state_dict().items()}, 0
    for _ in range(max_epochs):
        optimiser.zero_grad()
        loss = torch.nn.functional.huber_loss(net(xt), yt, delta=delta) + WEIGHT_DECAY * sum((p**2).sum() for p in net.parameters())
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            value = float(torch.nn.functional.huber_loss(net(xv), yv, delta=delta))
        if value < best - 1e-12:
            best, wait = value, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, torch.nn.Linear)]
    return {"weights": weights, "scaler": scaler, "mean": mean, "best_validation_huber": best,
            "n_parameters": trainable_parameter_count(x_train.shape[1], y_train.shape[1])}


def predict_mlp_data_only_windows(model, x):
    h = (np.asarray(x, float) - model["scaler"][0]) / model["scaler"][1]
    layers = model["weights"]
    for w, b in layers[:-1]:
        h = np.tanh(h @ w + b)
    w, b = layers[-1]
    return model["mean"] + h @ w + b


def fit_predict_mlp_simple(series, outdoor, blocks, origins, mode, seed, valid=None, **fit_kwargs):
    """Fit the arm on the group's own series (training block for the weights, validation block for early
    stopping) and forecast the 24 hours of each origin, shape (origins, 24), as the other black boxes do.

    With `valid` (True = usable hour; None = today) the rows whose target hours include a masked one are left out
    of the training and the validation sets, and the masked values inside the 168 h of lags are filled (S28:
    `fill_masked_load`; the fitting series reads only the past of each block's end, each origin only its own past)."""
    _check_mode(mode)
    s, te = np.asarray(series, float), np.asarray(outdoor, float)
    ok = None if valid is None else np.asarray(valid, dtype=bool)
    train, val = blocks["train"], blocks["validation"]
    steps = 1 if mode == "one_step" else SIMPLE_HORIZON

    def rows(start, stop):
        # first and last target hour (one step) or origin (day ahead) whose whole target lies in [start, stop)
        first = max(start, SIMPLE_CONTEXT)
        last = stop - steps + 1
        return np.arange(first, max(first, last))

    def pair(start, stop):
        r = rows(start, stop)
        if ok is None:
            return mlp_simple_inputs(s, te, r, mode), s[r[:, None] + np.arange(steps)[None, :]]
        known = fill_masked_load(s[:stop], ok[:stop])
        r = r[np.array([ok[i : i + steps].all() for i in r], dtype=bool)] if len(r) else r
        return mlp_simple_inputs(known, te, r, mode), known[r[:, None] + np.arange(steps)[None, :]]

    x_tr, y_tr = pair(train.start, train.stop)
    x_va, y_va = pair(val.start, val.stop)
    model = fit_mlp_data_only_windows(x_tr, y_tr, x_va, y_va, seed=seed, **fit_kwargs)
    origins = np.asarray(origins, dtype=int)
    if ok is not None:
        rows_out = []
        for o in origins:
            known = causal_series(s, ok, o)
            if mode == "one_step":
                x = mlp_simple_inputs(known, te, o + np.arange(SIMPLE_HORIZON), mode)
                rows_out.append(predict_mlp_data_only_windows(model, x).reshape(SIMPLE_HORIZON))
            else:
                rows_out.append(predict_mlp_data_only_windows(model, mlp_simple_inputs(known, te, np.array([o]), mode))[0])
        return np.vstack(rows_out)
    if mode == "one_step":
        targets = (origins[:, None] + np.arange(SIMPLE_HORIZON)[None, :]).ravel()
        return predict_mlp_data_only_windows(model, mlp_simple_inputs(s, te, targets, mode)).reshape(len(origins), SIMPLE_HORIZON)
    return predict_mlp_data_only_windows(model, mlp_simple_inputs(s, te, origins, mode))
