"""Spectral electrical term, Eqs. (21)-(23), and the total objective of Eq. (17)."""

import numpy as np
import pytest

from pi5rc.loss_spectral import (
    BINS,
    PERIODS_HOURS,
    band_energies,
    segment_count,
    spectral_loss,
    welch_spectrum,
)
from pi5rc.loss_total import total_loss

N = 4824


def sinusoid(period, amplitude=1.0, offset=0.0, n=N):
    t = np.arange(n)
    return offset + amplitude * np.sin(2 * np.pi * t / period)


def test_spectral_zero_for_equal_series():
    rng = np.random.default_rng(1)
    x = rng.normal(size=N) + 5
    assert spectral_loss({"A": x}, {"A": x.copy()}) == 0.0


def test_spectral_band_bins():
    assert BINS == (4, 28, 56, 84) and PERIODS_HOURS == (168, 24, 12, 8)
    assert 672 / 168 == 4 and 672 / 24 == 28 and 672 / 12 == 56 and 672 / 8 == 84
    for index, period in enumerate(PERIODS_HOURS):
        spectrum = welch_spectrum(sinusoid(period))
        assert int(np.argmax(spectrum)) == BINS[index]
        bands = band_energies(sinusoid(period))
        assert int(np.argmax(bands)) == index
        assert bands[index] > 100 * np.delete(bands, index).max()


def test_spectral_offset_invariance():
    a = band_energies(sinusoid(24))
    b = band_energies(sinusoid(24, offset=123.0))
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def test_spectral_amplitude_scaling():
    one = band_energies(sinusoid(24, 1.0))[1]
    two = band_energies(sinusoid(24, 2.0))[1]
    assert abs(two / one - 4.0) < 1e-9


def test_spectral_segments():
    assert segment_count(4824) == 13 and segment_count(1152) == 2
    assert segment_count(576) == 0
    with pytest.raises(ValueError):
        welch_spectrum(np.ones(576))
    with pytest.raises(ValueError):
        spectral_loss({"A": np.ones(576)}, {"A": np.ones(576)})


def test_spectral_loss_grows_when_a_band_is_lost_and_averages_groups():
    meas = sinusoid(24) + sinusoid(168)
    flat = np.zeros(N) + 1.0
    loss_flat = spectral_loss({"A": flat}, {"A": meas})
    loss_close = spectral_loss({"A": meas * 1.05}, {"A": meas})
    assert loss_flat > loss_close > 0
    both = spectral_loss({"A": flat, "B": meas}, {"A": meas, "B": meas})
    assert abs(both - loss_flat / 2) < 1e-9
    with pytest.raises(ValueError):
        spectral_loss({"A": meas}, {"B": meas})
    with pytest.raises(ValueError):
        spectral_loss({"A": meas}, {"A": meas}, eps=0.0)


def test_total_spectral_weight():
    base = total_loss(2.0, 3.0, 4.0, lambda_=0.5, mu=0.25)
    assert total_loss(2.0, 3.0, 4.0, lambda_=0.5, mu=0.25, eta=0.0, spectral=9.0) == base
    withspec = total_loss(2.0, 3.0, 4.0, lambda_=0.5, mu=0.25, eta=0.1, spectral=9.0)
    assert abs(withspec - (base + 0.1 * 9.0)) < 1e-12
    with pytest.raises(ValueError):
        total_loss(2.0, 3.0, 4.0, lambda_=0.5, mu=0.25, eta=-1.0)
