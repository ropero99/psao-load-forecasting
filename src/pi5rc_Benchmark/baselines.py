"""Black-box baselines of protocol v08: persistence, LightGBM and DLinear.

All forecast one group's energy series and return arrays of shape (origins, 24): in mode 'one_step' every
hour of the 24-hour window is a one-step-ahead forecast (the hour before it is known), in mode
'day_ahead' the whole window is forecast from the data before its origin. The baselines read the past
consumption of the group (that is how their published configurations work, and the asymmetry with the
physics arm is declared in the protocol) and the outdoor temperature at the target hour. No search is run
over their hyperparameters: LightGBM and DLinear use the fixed settings below, which are defaults of the
libraries or common choices and are flagged in the findings report as implementation decisions.
"""

from __future__ import annotations

import numpy as np

HORIZON = 24
CONTEXT = 168
MODES = ("one_step", "day_ahead")

LIGHTGBM_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "n_jobs": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
DLINEAR_PARAMS = {"kernel": 25, "learning_rate": 1e-3, "epochs": 25, "batch_size": 128}


def _check(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")


def anchors(origins, mode):
    """For each origin, the 24 pairs (anchor, step): the last known hour and the steps ahead of it."""
    origins = np.asarray(origins)
    j = np.arange(HORIZON)
    if mode == "one_step":
        a = origins[:, None] + j[None, :] - 1
        h = np.ones_like(a)
    else:
        a = np.repeat(origins[:, None] - 1, HORIZON, axis=1)
        h = np.tile(j + 1, (len(origins), 1))
    return a, h


def fill_masked_load(series, valid):
    """Copy of `series` with every masked hour (valid False) replaced (S28): by the value 24 h earlier when that hour is
    usable, else by linear interpolation between the nearest usable hours (the nearest one beyond an edge). The
    caller's arrays are never written into; the values of masked hours are never read (they may be NaN)."""
    s = np.asarray(series, float)
    ok = np.asarray(valid, dtype=bool)
    if ok.shape != s.shape:
        raise ValueError("valid must have one entry per hour of the series")
    out = s.copy()
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return out
    usable = np.flatnonzero(ok)
    if usable.size == 0:
        raise ValueError("valid leaves no usable hour")
    if not np.isfinite(s[usable]).all():
        raise ValueError("a usable hour has a non-finite load")
    back = bad - 24
    has_day = back >= 0
    has_day[has_day] = ok[back[has_day]]
    out[bad] = np.where(has_day, s[np.maximum(back, 0)], np.interp(bad, usable, s[usable]))
    return out


def causal_series(series, valid, origin, horizon=HORIZON):
    """The series as it is known at `origin`: the masked hours before it filled from the past alone (a right-hand
    interpolation anchor could be a target hour), then the `horizon` target hours as they are (all usable)."""
    s = np.asarray(series, float)
    ok = np.asarray(valid, dtype=bool)
    if not ok[origin : origin + horizon].all():
        raise ValueError("an origin with a masked target hour cannot be scored")
    return np.concatenate([fill_masked_load(s[:origin], ok[:origin]), s[origin : origin + horizon]])


def persistence(series, origins, mode, valid=None):
    """One step: the previous hour. Day ahead: the same hour of the previous day. With `valid` (True = usable) the
    lags that fall on masked hours are filled as in `fill_masked_load`, causally per origin."""
    _check(mode)
    if valid is not None:
        return np.vstack([persistence(causal_series(series, valid, o), [o], mode) for o in np.asarray(origins, dtype=int)])
    s = np.asarray(series, float)
    a, h = anchors(origins, mode)
    target = a + h
    return s[target - 1] if mode == "one_step" else s[target - 24]


def _calendar(timestamps, idx):
    stamps = np.asarray(timestamps).astype("datetime64[h]")[idx]
    day = stamps.astype("datetime64[D]")
    hour = (stamps - day.astype("datetime64[h]")).astype(float)
    weekday = ((day.astype(int) + 3) % 7).astype(float)
    return [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7)]


def lightgbm_features(series, outdoor, timestamps, anchor, step):
    """Features of the target hour t = anchor + step, using only data up to the anchor and the exogenous
    outdoor temperature and calendar of t: last values, the same hour yesterday and last week, the mean of
    the last 24 hours, the outdoor temperature at t and at the anchor, and the step."""
    s, te = np.asarray(series, float), np.asarray(outdoor, float)
    a, h = np.asarray(anchor), np.asarray(step)
    t = a + h
    cum = np.r_[0.0, np.cumsum(s)]
    mean24 = (cum[a + 1] - cum[a - 23]) / 24.0
    cols = [s[a], s[a - 1], s[a - 2], s[t - 24], s[t - 168], mean24, te[t], te[a], h.astype(float),
            *_calendar(timestamps, t)]
    return np.column_stack(cols)


def fit_predict_lightgbm(series, outdoor, timestamps, blocks, origins, mode, seed, valid=None):
    """Train on the training block only and forecast the given origins. Fixed settings, no search.

    With `valid` (True = usable hour; None = today) the training samples whose target hour is masked are left out and
    the masked values inside the lag features are filled (`fill_masked_load`; the training series uses the training
    block alone, each origin only its own past).

    Uses the native lightgbm.train API (the scikit-learn wrapper would add a dependency)."""
    import lightgbm as lgb

    _check(mode)
    s = np.asarray(series, float)
    train_stop = blocks["train"].stop
    steps = [1] if mode == "one_step" else list(range(1, HORIZON + 1))
    xs, ys = [], []
    ok = None if valid is None else np.asarray(valid, dtype=bool)
    s_train = s if ok is None else fill_masked_load(s[:train_stop], ok[:train_stop])
    for step in steps:
        a = np.arange(CONTEXT, train_stop - step)
        if ok is not None:
            a = a[ok[a + step]]
        xs.append(lightgbm_features(s_train, outdoor, timestamps, a, np.full_like(a, step)))
        ys.append(s_train[a + step])
    params = {
        "objective": "regression",
        "learning_rate": LIGHTGBM_PARAMS["learning_rate"],
        "num_leaves": LIGHTGBM_PARAMS["num_leaves"],
        "min_data_in_leaf": LIGHTGBM_PARAMS["min_child_samples"],
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
        "seed": int(seed),
    }
    booster = lgb.train(params, lgb.Dataset(np.vstack(xs), np.concatenate(ys)), num_boost_round=LIGHTGBM_PARAMS["n_estimators"])
    if ok is not None:
        rows = []
        for o in np.asarray(origins, dtype=int):
            a, h = anchors([o], mode)
            x = lightgbm_features(causal_series(s, ok, o), outdoor, timestamps, a.ravel(), h.ravel())
            rows.append(booster.predict(x).reshape(a.shape))
        return np.vstack(rows)
    a, h = anchors(origins, mode)
    x = lightgbm_features(s, outdoor, timestamps, a.ravel(), h.ravel())
    return booster.predict(x).reshape(a.shape)


def fit_predict_dlinear(series, blocks, origins, mode, seed, *, params=None, valid=None):
    """DLinear (moving-average decomposition and two linear layers) on the group's own energy series, 168
    hours of context, trained on the training block only. Fixed settings, no search. With `valid` (True = usable;
    None = today) the windows whose target hours include a masked one are not trained on, the normalisation reads the
    usable training hours and the masked values of the context are filled (`fill_masked_load`)."""
    import torch

    _check(mode)
    p = {**DLINEAR_PARAMS, **(params or {})}
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dtype = torch.float64
    s = np.asarray(series, float)
    ok = None if valid is None else np.asarray(valid, dtype=bool)
    if ok is not None:
        s_train = fill_masked_load(s[: blocks["train"].stop], ok[: blocks["train"].stop])
        train = s_train[blocks["train"]][ok[blocks["train"]]]
    else:
        train = s[blocks["train"]]
    mean, std = float(train.mean()), float(train.std()) or 1.0
    z = (s - mean) / std if ok is None else (s_train - mean) / std
    pred_len = 1 if mode == "one_step" else HORIZON
    kernel = p["kernel"]

    class DLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seasonal = torch.nn.Linear(CONTEXT, pred_len, dtype=dtype)
            self.trend = torch.nn.Linear(CONTEXT, pred_len, dtype=dtype)

        def forward(self, x):
            pad = (kernel - 1) // 2
            padded = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], dim=1)
            trend = torch.nn.functional.avg_pool1d(padded[:, None, :], kernel, stride=1)[:, 0, :]
            return self.seasonal(x - trend) + self.trend(trend)

    anchors_train = np.arange(CONTEXT, blocks["train"].stop - pred_len + 1)
    if ok is not None:
        anchors_train = np.array([a for a in anchors_train if ok[a : a + pred_len].all()], dtype=int)
    x = np.stack([z[a - CONTEXT : a] for a in anchors_train])
    y = np.stack([z[a : a + pred_len] for a in anchors_train])
    xt, yt = torch.as_tensor(x, dtype=dtype), torch.as_tensor(y, dtype=dtype)
    net = DLinear()
    optimiser = torch.optim.Adam(net.parameters(), lr=p["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(p["epochs"]):
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(xt), p["batch_size"]):
            batch = order[start : start + p["batch_size"]]
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xt[batch]), yt[batch])
            loss.backward()
            optimiser.step()
    origins = np.asarray(origins)
    out = np.empty((len(origins), HORIZON))
    if ok is not None:
        with torch.no_grad():
            for i, o in enumerate(origins):
                zo = (causal_series(s, ok, o) - mean) / std
                if mode == "day_ahead":
                    xin = torch.as_tensor(zo[None, o - CONTEXT : o], dtype=dtype)
                else:
                    xin = torch.as_tensor(np.stack([zo[t - CONTEXT : t] for t in o + np.arange(HORIZON)]), dtype=dtype)
                out[i] = net(xin).numpy().reshape(HORIZON)
        return out * std + mean
    with torch.no_grad():
        if mode == "day_ahead":
            xin = torch.as_tensor(np.stack([z[o - CONTEXT : o] for o in origins]), dtype=dtype)
            out[:] = net(xin).numpy()
        else:
            a, _ = anchors(origins, mode)
            target = a + 1
            xin = torch.as_tensor(np.stack([z[t - CONTEXT : t] for t in target.ravel()]), dtype=dtype)
            out[:] = net(xin).numpy().reshape(out.shape)
    return out * std + mean


__all__ = ["HORIZON", "anchors", "causal_series", "fill_masked_load", "fit_predict_dlinear", "fit_predict_lightgbm", "persistence"]
