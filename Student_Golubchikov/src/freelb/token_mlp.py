"""Learn token-wise ascent weights with a truncated one-step adversarial objective."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import FreeLBConfig


class TokenMLP(nn.Module):
    """Shared 2 -> hidden -> 1 network; unit weights at initialization."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: Tensor) -> Tensor:
        return 2.0 * torch.sigmoid(self.net(features))


def _broadcast(vector: Tensor, target: Tensor) -> Tensor:
    return vector.reshape(-1, *([1] * (target.ndim - 1)))


def learned_ascent_step(
    delta: Tensor,
    gradient: Tensor,
    mask: Tensor,
    config: FreeLBConfig,
    controller: TokenMLP,
    step: int,
) -> Tensor:
    """Keep the graph only through the MLP, normalization and projection.

    Features are log(token gradient norm / mean non-padding token norm) and
    normalized ascent index. The returned graph must be differentiated using
    the NEXT loss's perturbation gradient, before updating controller weights.
    """
    gradient = gradient.detach().float() * mask
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite perturbation gradient")
    token_norm = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
    count = mask.reshape(mask.shape[0], -1).sum(1).clamp_min(1)
    mean_norm = token_norm.reshape(token_norm.shape[0], -1).sum(1) / count
    relative = token_norm / _broadcast(mean_norm.clamp_min(1e-12), token_norm)
    features = torch.cat([
        relative.clamp_min(1e-6).log().clamp(-12, 12),
        torch.full_like(token_norm, step / max(config.num_forwards - 2, 1)),
    ], dim=-1).detach()
    weights = controller(features)
    weighted = gradient * weights
    norm = torch.linalg.vector_norm(weighted.reshape(weighted.shape[0], -1), dim=1)
    direction = weighted / _broadcast(norm.clamp_min(1e-12), weighted)
    candidate = (delta.detach() + config.step_size * direction) * mask
    if config.max_norm is not None:
        norm = torch.linalg.vector_norm(candidate.reshape(candidate.shape[0], -1), dim=1)
        scale = (config.max_norm / norm.clamp_min(1e-12)).clamp(max=1)
        candidate = candidate * _broadcast(scale, candidate)
    return candidate
