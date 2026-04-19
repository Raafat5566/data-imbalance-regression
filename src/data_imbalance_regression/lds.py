from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import convolve1d
from scipy.signal.windows import triang


class LabelDensityEstimator:
    """Label Distribution Smoothing (LDS) helper for continuous targets."""

    @staticmethod
    def get_kernel_window(kernel: str, ks: int, sigma: float) -> np.ndarray:
        if ks % 2 != 1:
            raise ValueError("ks must be odd")
        half_ks = ks // 2

        if kernel == "gaussian":
            x = np.arange(-half_ks, half_ks + 1)
            w = np.exp(-(x**2) / (2 * sigma**2))
        elif kernel == "triang":
            w = triang(ks)
        elif kernel == "laplace":
            x = np.arange(-half_ks, half_ks + 1)
            w = np.exp(-np.abs(x) / sigma)
        else:
            raise ValueError(f"Unknown kernel type: {kernel}")

        return w / w.sum()

    def compute_weights(
        self,
        y: torch.Tensor,
        bin_scale: float = 10.0,
        kernel: str = "gaussian",
        ks: int = 5,
        sigma: float = 2.0,
        weighting: str = "inv",
        clip_min_count: float = 5.0,
        clip_max_count: float = 1000.0,
    ) -> torch.Tensor:
        if y.dim() != 1:
            raise ValueError("y must be shape [N]")

        labels = y.detach().cpu().numpy().astype(np.float32)
        y_min, y_max = labels.min(), labels.max()
        bin_start = int(np.floor(y_min * bin_scale))
        bin_end = int(np.ceil(y_max * bin_scale)) + 1

        bin_keys = np.arange(bin_start, bin_end + 1, dtype=np.int32)
        value_dict = {k: 0 for k in bin_keys}

        label_keys: list[int] = []
        for val in labels:
            key = int(np.round(float(val) * bin_scale))
            key = max(bin_start, min(bin_end, key))
            label_keys.append(key)
            value_dict[key] += 1

        value_dict = {k: np.clip(v, clip_min_count, clip_max_count) for k, v in value_dict.items()}

        window = self.get_kernel_window(kernel, ks, sigma)
        counts = np.asarray([value_dict[k] for k in bin_keys], dtype=np.float32)
        smoothed = convolve1d(counts, weights=window, mode="reflect")

        per_label_count = np.asarray([smoothed[k - bin_start] for k in label_keys], dtype=np.float32)

        if weighting == "inv":
            weights = 1.0 / per_label_count
        elif weighting == "sqrinv":
            weights = 1.0 / np.sqrt(per_label_count)
        else:
            raise ValueError("weighting must be 'inv' or 'sqrinv'")

        weights *= (len(weights) / np.sum(weights))
        return torch.as_tensor(weights, dtype=torch.float32)
