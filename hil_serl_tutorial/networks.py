from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def build_mlp(
    sizes: list[int], activation: type[nn.Module], output_activation: type[nn.Module]
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for idx in range(len(sizes) - 1):
        act = activation if idx < len(sizes) - 2 else output_activation
        layers.extend([nn.Linear(sizes[idx], sizes[idx + 1]), act()])
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    def __init__(
        self, obs_dim: int, action_dim: int, hidden_sizes: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.backbone = build_mlp([obs_dim, *hidden_sizes], nn.ReLU, nn.ReLU)
        last_dim = hidden_sizes[-1]
        self.mu_layer = nn.Linear(last_dim, action_dim)
        self.log_std_layer = nn.Linear(last_dim, action_dim)

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        with_logprob: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.backbone(obs)
        mu = self.mu_layer(features)
        log_std = self.log_std_layer(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        distribution = Normal(mu, std)
        pre_tanh = mu if deterministic else distribution.rsample()

        log_prob = None
        if with_logprob:
            log_prob = distribution.log_prob(pre_tanh).sum(dim=-1)
            correction = 2.0 * (np.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
            log_prob = log_prob - correction.sum(dim=-1)

        action = torch.tanh(pre_tanh)
        return action, log_prob


class QNetwork(nn.Module):
    def __init__(
        self, obs_dim: int, action_dim: int, hidden_sizes: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.net = build_mlp(
            [obs_dim + action_dim, *hidden_sizes, 1], nn.ReLU, nn.Identity
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))
