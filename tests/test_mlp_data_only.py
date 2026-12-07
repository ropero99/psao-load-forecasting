"""E7 arm five (protocol v09): a data-only MLP, unbounded output, starting from the training mean."""

import numpy as np
import pytest

pytest.importorskip("torch")

from pi5rc_Benchmark.mlp_data_only import fit_mlp_data_only, predict_mlp_data_only

N = 600
BLOCKS = {"train": slice(0, 400), "validation": slice(400, 500), "test": slice(500, 600)}


def _data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, 12))
    y = 4.0 + 4.0 * np.tanh(x[:, 0]) + 0.05 * rng.normal(size=N)  # swings by +-4 around a mean of 4
    return x, y


def test_the_output_is_not_bounded_by_the_correction_cap():
    x, y = _data()
    model = fit_mlp_data_only(y, x, BLOCKS, seed=1, max_epochs=300)
    pred = predict_mlp_data_only(model, x[BLOCKS["test"]])
    assert np.abs(pred - y[BLOCKS["test"]]).mean() < 1.0
    assert (pred.max() - pred.min()) > 0.25 * y[BLOCKS["train"]].mean() * 2  # wider than the bound of the hybrid


def test_it_starts_from_the_training_mean_and_is_reproducible():
    x, y = _data()
    zero = fit_mlp_data_only(y, x, BLOCKS, seed=1, max_epochs=0)
    assert abs(predict_mlp_data_only(zero, x[:5]) - y[BLOCKS["train"]].mean()).max() < 1.0
    a = fit_mlp_data_only(y, x, BLOCKS, seed=2, max_epochs=20)
    b = fit_mlp_data_only(y, x, BLOCKS, seed=2, max_epochs=20)
    np.testing.assert_array_equal(predict_mlp_data_only(a, x[:10]), predict_mlp_data_only(b, x[:10]))
