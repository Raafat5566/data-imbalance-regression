import torch

from data_imbalance_regression.losses import weighted_mse_loss


def test_weighted_mse_matches_manual() -> None:
    y_hat = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([0.0, 2.0, 5.0])
    w = torch.tensor([1.0, 2.0, 0.5])

    got = weighted_mse_loss(y_hat, y, w)
    expected = torch.mean(((y_hat - y) ** 2) * w)

    assert torch.allclose(got, expected)
