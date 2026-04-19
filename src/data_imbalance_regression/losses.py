import torch
import torch.nn.functional as F


def _expand_weights(loss: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return loss
    # Support common loader shapes: [B], [B,1], [1,B] for elementwise losses.
    if weights.dim() > loss.dim():
        weights = weights.squeeze()
    if loss.dim() > weights.dim():
        view_shape = list(weights.shape) + [1] * (loss.dim() - weights.dim())
        weights = weights.view(*view_shape)
    return loss * weights


def weighted_mse_loss(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    loss = (inputs - targets) ** 2
    return torch.mean(_expand_weights(loss, weights))


def weighted_l1_loss(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    loss = F.l1_loss(inputs, targets, reduction="none")
    return torch.mean(_expand_weights(loss, weights))


def weighted_focal_mse_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    activate: str = "sigmoid",
    beta: float = 0.2,
    gamma: float = 1.0,
) -> torch.Tensor:
    loss = (inputs - targets) ** 2
    delta = torch.abs(inputs - targets)
    if activate == "tanh":
        focal = torch.tanh(beta * delta) ** gamma
    else:
        focal = (2 * torch.sigmoid(beta * delta) - 1) ** gamma
    return torch.mean(_expand_weights(loss * focal, weights))


def weighted_focal_l1_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    activate: str = "sigmoid",
    beta: float = 0.2,
    gamma: float = 1.0,
) -> torch.Tensor:
    loss = F.l1_loss(inputs, targets, reduction="none")
    delta = torch.abs(inputs - targets)
    if activate == "tanh":
        focal = torch.tanh(beta * delta) ** gamma
    else:
        focal = (2 * torch.sigmoid(beta * delta) - 1) ** gamma
    return torch.mean(_expand_weights(loss * focal, weights))


def weighted_huber_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    beta: float = 1.0,
) -> torch.Tensor:
    l1 = torch.abs(inputs - targets)
    loss = torch.where(l1 < beta, 0.5 * l1**2 / beta, l1 - 0.5 * beta)
    return torch.mean(_expand_weights(loss, weights))
