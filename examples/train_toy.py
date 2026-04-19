from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_imbalance_regression.datasets import SequentialDataset
from data_imbalance_regression.lds import LabelDensityEstimator
from data_imbalance_regression.losses import weighted_mse_loss
from data_imbalance_regression.reproducibility import seed_everything


class TinyGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def make_synthetic_timeseries(n: int = 1200, features: int = 6):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, features)).astype(np.float32)

    y = 0.6 * x[:, 0] - 0.3 * x[:, 1] + 0.1 * rng.normal(size=n)
    rare_mask = rng.random(n) < 0.08
    y[rare_mask] += rng.normal(loc=2.5, scale=0.4, size=rare_mask.sum())

    return torch.tensor(x), torch.tensor(y, dtype=torch.float32)


def main() -> None:
    seed_everything(7)

    x, y = make_synthetic_timeseries()
    ds = SequentialDataset(x=x, y=y, seq_length=20)

    lds = LabelDensityEstimator()
    weights = lds.compute_weights(y)
    ds.set_densities(weights)

    dl = DataLoader(ds, batch_size=64, shuffle=True)

    model = TinyGRU(input_dim=x.size(1))
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(3):
        epoch_loss = 0.0
        for x_seq, y_true, w in dl:
            pred = model(x_seq)
            loss = weighted_mse_loss(pred, y_true, w)
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += float(loss.item())
        print(f"epoch={epoch + 1}, loss={epoch_loss / len(dl):.4f}")


if __name__ == "__main__":
    main()
