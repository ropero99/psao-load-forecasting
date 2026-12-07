"""Internal reference arms of protocol v09 (experiments E0, E1, E2 and E7).

(a) The hour-of-day by weekday/weekend profile, optionally plus a cubic polynomial of the outdoor
temperature, fitted by least squares on the training block only. (b) The seasonal-naive forecast at 168 h.
The temperature at the target hour is a known exogenous input, as it is for the physics arm, so the
profile arms give the same forecast in the one-step and the day-ahead mode.
"""

from __future__ import annotations

import numpy as np

HORIZON = 24
SEASON = 168
MIN_TRAIN_HOURS = 48  # at least one observation per profile cell is needed for a determined fit


def _cells(timestamps):
    """Profile cell of each hour: hour of day plus 24 on weekends (Monday is day 0)."""
    stamps = np.asarray(timestamps).astype("datetime64[h]")
    hour = stamps.astype(np.int64) % 24
    weekend = ((stamps.astype("datetime64[D]").astype(np.int64) + 3) % 7) >= 5
    return hour + 24 * weekend.astype(np.int64)


def _design(cells, temperature, cubic, centre, scale):
    x = np.zeros((len(cells), 48 + (3 if cubic else 0)))
    x[np.arange(len(cells)), cells] = 1.0
    if cubic:
        z = (np.asarray(temperature, float) - centre) / scale
        x[:, 48:] = np.stack([z, z**2, z**3], axis=1)
    return x


def fit_profile(series, temperature, timestamps, train, *, cubic):
    """Least-squares fit on the `train` slice only. Returns the coefficients and what prediction needs."""
    series = np.asarray(series, float)
    temperature = np.asarray(temperature, float)
    cells = _cells(timestamps)
    idx = np.arange(len(series))[train]
    if len(idx) < MIN_TRAIN_HOURS or len(np.unique(cells[idx])) < 48:
        raise ValueError("The training block must cover every hour-of-day by weekday/weekend cell")
    centre = float(temperature[idx].mean())
    scale = float(temperature[idx].std()) or 1.0
    x = _design(cells[idx], temperature[idx], cubic, centre, scale)
    coef, *_ = np.linalg.lstsq(x, series[idx], rcond=None)
    return {"coef": coef, "cubic": cubic, "centre": centre, "scale": scale}


def profile_predictions(model, temperature, timestamps, origins):
    """Forecasts of shape (origins, 24) for the window starting at each origin."""
    cells = _cells(timestamps)
    temperature = np.asarray(temperature, float)
    out = []
    for o in origins:
        window = slice(o, o + HORIZON)
        x = _design(cells[window], temperature[window], model["cubic"], model["centre"], model["scale"])
        out.append(x @ model["coef"])
    return np.stack(out)


def seasonal_naive_predictions(series, origins):
    """The window one week earlier than each origin; it lies wholly before the origin."""
    series = np.asarray(series, float)
    if min(origins) < SEASON:
        raise ValueError("Every origin needs one full week of history")
    return np.stack([series[o - SEASON : o - SEASON + HORIZON] for o in origins])
