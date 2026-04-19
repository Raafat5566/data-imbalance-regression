import torch

from data_imbalance_regression.lds import LabelDensityEstimator


def test_lds_weights_are_positive() -> None:
    y = torch.tensor([0.0, 0.1, 0.2, 0.2, 4.0, 4.1], dtype=torch.float32)
    lds = LabelDensityEstimator()
    w = lds.compute_weights(y)

    assert w.shape == y.shape
    assert torch.all(w > 0)
