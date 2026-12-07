"""Spectral electrical term, Eqs. (21)-(23): Welch band energies of the hourly series (r15).

Per group, the concatenated hourly series of a contiguous block is cut into M segments of length
L = 672 hours with hop 336 (fifty per cent overlap); the mean of each segment is removed, a Hann
window is applied (periodic, as scipy.signal.get_window('hann', L) builds it) and the squared
modulus of the discrete Fourier transform is averaged over the segments (Eq. 21). The four bands are
read at the bins 4, 28, 56 and 84, exactly the weekly, daily, semi-daily and eight-hour cycles because
672 is divisible by 168, 24, 12 and 8 (Eq. 22). The loss is the squared logarithm of the ratio of the
predicted to the measured band energy, averaged over the four bands and the groups (Eq. 23).

Open points of the revision that this module fixes explicitly: the Hann convention (periodic) and the
small constant eps of Eq. (23), which r15 only requires to be positive (default 1e-6).
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["Spectral electrical term"],
    "equations": ["21", "22", "23"],
    "invariants": [
        "spectral_zero_for_equal_series",
        "spectral_band_bins",
        "spectral_offset_invariance",
        "spectral_amplitude_scaling",
        "spectral_segments",
    ],
}

import numpy as np

LENGTH = 672
HOP = 336
BINS = (4, 28, 56, 84)  # weekly 168 h, daily 24 h, semi-daily 12 h, eight-hour cycles
PERIODS_HOURS = (168, 24, 12, 8)


def segment_count(block_length, length=LENGTH, hop=HOP):
    """Number of Welch segments of a contiguous block (4824 -> 13, 1152 -> 2)."""
    if block_length < length:
        return 0
    return 1 + (block_length - length) // hop


def _hann(length):
    n = np.arange(length)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / length)  # periodic Hann


def welch_spectrum(series, length=LENGTH, hop=HOP):
    """Eq. (21): the Welch power spectrum at the bins j = 0 .. length // 2 (cycles per hour j / length)."""
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("The series must be one finite hourly array")
    m = segment_count(x.size, length, hop)
    if m < 1:
        raise ValueError(
            f"A block of {x.size} hours is shorter than one {length}-hour segment: no spectral term"
        )
    w = _hann(length)
    norm = m * np.sum(w**2)
    total = np.zeros(length // 2 + 1)
    for k in range(m):
        seg = x[k * hop : k * hop + length]
        spectrum = np.fft.rfft(w * (seg - seg.mean()))
        total += np.abs(spectrum) ** 2
    return total / norm


def band_energies(series, length=LENGTH, hop=HOP):
    """Eq. (22): the spectrum read at the four bins, in the order weekly, daily, semi-daily, eight-hour."""
    spectrum = welch_spectrum(series, length, hop)
    return spectrum[list(BINS)]


def spectral_loss(pred_by_group, meas_by_group, eps=1e-6):
    """Eq. (23): mean over groups and bands of the squared log ratio of predicted to measured energy."""
    if set(pred_by_group) != set(meas_by_group) or not pred_by_group:
        raise ValueError("Predicted and measured series must cover the same nonempty set of groups")
    if not eps > 0:
        raise ValueError("eps must be positive")
    total = 0.0
    for name in pred_by_group:
        bp = band_energies(pred_by_group[name])
        bm = band_energies(meas_by_group[name])
        total += float(np.sum(np.log((bp + eps) / (bm + eps)) ** 2))
    return total / (len(BINS) * len(pred_by_group))
