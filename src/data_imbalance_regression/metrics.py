from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have same shape")
    return float(np.mean(np.abs(y_pred - y_true)))


def grouped_mae(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    groups = np.asarray(groups)
    if not (y_true.shape == y_pred.shape == groups.shape):
        raise ValueError("y_true, y_pred, and groups must have identical shape")

    out: dict[str, float] = {}
    for g in np.unique(groups):
        mask = groups == g
        out[str(g)] = float(np.mean(np.abs(y_pred[mask] - y_true[mask])))
    return out
