from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import triang


def calibrate_mean_var(
    matrix: torch.Tensor,
    m1: torch.Tensor,
    v1: torch.Tensor,
    m2: torch.Tensor,
    v2: torch.Tensor,
    clip_min: float = 0.1,
    clip_max: float = 10.0,
) -> torch.Tensor:
    if torch.sum(v1) < 1e-10:
        return matrix
    if (v1 == 0.0).any():
        valid = v1 != 0.0
        factor = torch.clamp(v2[valid] / v1[valid], clip_min, clip_max)
        matrix[:, valid] = (matrix[:, valid] - m1[valid]) * torch.sqrt(factor) + m2[valid]
        return matrix

    factor = torch.clamp(v2 / v1, clip_min, clip_max)
    return (matrix - m1) * torch.sqrt(factor) + m2


class FDS(nn.Module):
    """Feature Distribution Smoothing for imbalanced regression."""

    def __init__(
        self,
        feature_dim: int,
        bucket_num: int = 100,
        bucket_start: int = 0,
        start_update: int = 0,
        start_smooth: int = 1,
        kernel: str = "gaussian",
        ks: int = 5,
        sigma: float = 2.0,
        momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.bucket_num = bucket_num
        self.bucket_start = bucket_start
        self.half_ks = (ks - 1) // 2
        self.momentum = momentum
        self.start_update = start_update
        self.start_smooth = start_smooth

        self.register_buffer("kernel_window", self._get_kernel_window(kernel, ks, sigma))
        self.register_buffer("epoch", torch.tensor(int(start_smooth), dtype=torch.long))

        n_buckets = bucket_num - bucket_start
        self.register_buffer("running_mean", torch.zeros(n_buckets, feature_dim))
        self.register_buffer("running_var", torch.ones(n_buckets, feature_dim))
        self.register_buffer("running_mean_last_epoch", torch.zeros(n_buckets, feature_dim))
        self.register_buffer("running_var_last_epoch", torch.ones(n_buckets, feature_dim))
        self.register_buffer("smoothed_mean_last_epoch", torch.zeros(n_buckets, feature_dim))
        self.register_buffer("smoothed_var_last_epoch", torch.ones(n_buckets, feature_dim))
        self.register_buffer("num_samples_tracked", torch.zeros(n_buckets))

    @staticmethod
    def _get_kernel_window(kernel: str, ks: int, sigma: float) -> torch.Tensor:
        if kernel not in {"gaussian", "triang", "laplace"}:
            raise ValueError("kernel must be one of: gaussian, triang, laplace")
        half_ks = (ks - 1) // 2

        if kernel == "gaussian":
            base = np.array([0.0] * half_ks + [1.0] + [0.0] * half_ks, dtype=np.float32)
            smooth = gaussian_filter1d(base, sigma=sigma)
            win = smooth / smooth.sum()
        elif kernel == "triang":
            win = triang(ks)
            win = win / win.sum()
        else:
            xs = np.arange(-half_ks, half_ks + 1)
            win = np.exp(-np.abs(xs) / sigma)
            win = win / win.sum()

        logging.info("Using FDS kernel=%s ks=%s sigma=%s", kernel, ks, sigma)
        return torch.tensor(win, dtype=torch.float32)

    def _get_bucket_idx(self, labels: torch.Tensor) -> torch.Tensor:
        max_bucket = self.bucket_num - 1
        return torch.clamp(labels.long(), self.bucket_start, max_bucket)

    def _update_last_epoch_stats(self) -> None:
        self.running_mean_last_epoch.copy_(self.running_mean)
        self.running_var_last_epoch.copy_(self.running_var)

        self.smoothed_mean_last_epoch = F.conv1d(
            F.pad(
                self.running_mean_last_epoch.unsqueeze(1).permute(2, 1, 0),
                pad=(self.half_ks, self.half_ks),
                mode="reflect",
            ),
            self.kernel_window.view(1, 1, -1),
        ).permute(2, 1, 0).squeeze(1)

        self.smoothed_var_last_epoch = F.conv1d(
            F.pad(
                self.running_var_last_epoch.unsqueeze(1).permute(2, 1, 0),
                pad=(self.half_ks, self.half_ks),
                mode="reflect",
            ),
            self.kernel_window.view(1, 1, -1),
        ).permute(2, 1, 0).squeeze(1)

    def update_last_epoch_stats(self, epoch: int) -> None:
        last_epoch = int(self.epoch.item())
        if epoch == last_epoch + 1:
            self.epoch.fill_(epoch)
            self._update_last_epoch_stats()

    def update_running_stats(self, features: torch.Tensor, labels: torch.Tensor, epoch: int) -> None:
        if epoch < int(self.epoch.item()):
            return
        if labels.dim() > 1:
            labels = labels.view(-1)

        buckets = self._get_bucket_idx(labels)
        for bucket in torch.unique(buckets):
            bucket_i = int(bucket.item())
            stat_idx = bucket_i - self.bucket_start
            mask = buckets == bucket_i
            feats = features[mask]
            n = feats.size(0)
            if n == 0:
                continue

            mean = feats.mean(0)
            var = feats.var(0, unbiased=(n != 1))

            self.num_samples_tracked[stat_idx] += n
            factor = self.momentum if self.momentum is not None else (1 - n / float(self.num_samples_tracked[stat_idx]))
            if epoch == self.start_update:
                factor = 0.0

            self.running_mean[stat_idx] = (1 - factor) * mean + factor * self.running_mean[stat_idx]
            self.running_var[stat_idx] = (1 - factor) * var + factor * self.running_var[stat_idx]

    def smooth(self, features: torch.Tensor, labels: torch.Tensor, epoch: int) -> torch.Tensor:
        if epoch < self.start_smooth:
            return features
        if labels.dim() > 1:
            labels = labels.view(-1)

        buckets = self._get_bucket_idx(labels)
        out = torch.empty_like(features)
        for bucket in torch.unique(buckets):
            bucket_i = int(bucket.item())
            stat_idx = bucket_i - self.bucket_start
            mask = buckets == bucket_i
            out[mask] = calibrate_mean_var(
                features[mask],
                self.running_mean_last_epoch[stat_idx],
                self.running_var_last_epoch[stat_idx],
                self.smoothed_mean_last_epoch[stat_idx],
                self.smoothed_var_last_epoch[stat_idx],
            )
        return out
