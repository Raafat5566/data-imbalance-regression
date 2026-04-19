from __future__ import annotations

import warnings

import torch
from torch.utils.data import Dataset


class SequentialDataset(Dataset):
    """Sliding-window sequence dataset for regression.

    Returns `(x, y, w)` where `w` defaults to 1.0 unless densities are attached.
    """

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        seq_length: int,
    ) -> None:
        if x.dim() != 2:
            raise ValueError("x must have shape [N, F]")
        if y.dim() != 1:
            raise ValueError("y must have shape [N]")
        if x.size(0) != y.size(0):
            raise ValueError("x and y must have same first dimension")
        if seq_length < 1:
            raise ValueError("seq_length must be >= 1")
        if x.size(0) <= seq_length:
            raise ValueError("x length must be greater than seq_length")

        self.x = x
        self.y = y
        self.seq_length = seq_length
        self.densities: torch.Tensor | None = None
        self.all_densities: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.x.size(0) - self.seq_length

    def __getitem__(self, index: int):
        x_seq = self.x[index : index + self.seq_length]
        y_eff_idx = index + self.seq_length - 1
        y_val = self.y[y_eff_idx]

        if self.all_densities is not None:
            w = self.all_densities[:, y_eff_idx]
        elif self.densities is not None:
            w = self.densities[y_eff_idx].view(1)
        else:
            w = torch.ones(1, dtype=self.x.dtype)

        return x_seq, y_val, w

    def set_densities(self, densities: torch.Tensor) -> None:
        if densities.dim() != 1 or densities.size(0) != self.y.size(0):
            warnings.warn("densities must have shape [N].", stacklevel=2)
            return
        self.densities = densities.detach().clone()

    def set_all_densities(self, all_densities: torch.Tensor) -> None:
        if all_densities.dim() != 2 or all_densities.size(1) != self.y.size(0):
            warnings.warn("all_densities must have shape [K, N].", stacklevel=2)
            return
        self.all_densities = all_densities.detach().clone()
