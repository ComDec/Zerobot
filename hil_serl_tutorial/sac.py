from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hil_serl_tutorial.networks import QNetwork, SquashedGaussianActor


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        device: str = "cpu",
        hidden_sizes: tuple[int, ...] = (128, 128),
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        alpha: float = 0.2,
        autotune: bool = True,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = hidden_sizes
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        self.autotune = autotune
        self.fixed_alpha = alpha

        self.actor = SquashedGaussianActor(obs_dim, action_dim, hidden_sizes).to(
            self.device
        )
        self.q1 = QNetwork(obs_dim, action_dim, hidden_sizes).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_sizes).to(self.device)
        self.target_q1 = copy.deepcopy(self.q1).to(self.device)
        self.target_q2 = copy.deepcopy(self.q2).to(self.device)
        self.target_q1.requires_grad_(False)
        self.target_q2.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr
        )

        if autotune:
            self.target_entropy = -float(action_dim)
            self.log_alpha = nn.Parameter(
                torch.tensor(np.log(alpha), dtype=torch.float32, device=self.device)
            )
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        else:
            self.target_entropy = None
            self.log_alpha = None
            self.alpha_optimizer = None

    @property
    def alpha(self) -> torch.Tensor:
        if self.autotune and self.log_alpha is not None:
            return self.log_alpha.exp()
        return torch.tensor(self.fixed_alpha, dtype=torch.float32, device=self.device)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_tensor = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor(
                obs_tensor, deterministic=deterministic, with_logprob=False
            )
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(
            batch["actions"], dtype=torch.float32, device=self.device
        )
        rewards = torch.as_tensor(
            batch["rewards"], dtype=torch.float32, device=self.device
        )
        next_obs = torch.as_tensor(
            batch["next_obs"], dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        alpha = self.alpha.detach()

        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs)
            target_q1 = self.target_q1(next_obs, next_action)
            target_q2 = self.target_q2(next_obs, next_action)
            target_q = torch.min(
                target_q1, target_q2
            ) - alpha * next_log_prob.unsqueeze(-1)
            backup = rewards + self.gamma * (1.0 - dones) * target_q

        current_q1 = self.q1(obs, actions)
        current_q2 = self.q2(obs, actions)
        critic_loss = F.mse_loss(current_q1, backup) + F.mse_loss(current_q2, backup)

        self.q_optimizer.zero_grad()
        critic_loss.backward()
        self.q_optimizer.step()

        for param in self.q1.parameters():
            param.requires_grad_(False)
        for param in self.q2.parameters():
            param.requires_grad_(False)

        new_action, log_prob = self.actor(obs)
        q1_pi = self.q1(obs, new_action)
        q2_pi = self.q2(obs, new_action)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (alpha * log_prob.unsqueeze(-1) - q_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param in self.q1.parameters():
            param.requires_grad_(True)
        for param in self.q2.parameters():
            param.requires_grad_(True)

        alpha_loss_value = 0.0
        if (
            self.autotune
            and self.log_alpha is not None
            and self.alpha_optimizer is not None
        ):
            alpha_loss = -(
                self.log_alpha * (log_prob + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.item())

        self._soft_update(self.q1, self.target_q1)
        self._soft_update(self.q2, self.target_q2)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.detach().cpu().item()),
            "alpha_loss": alpha_loss_value,
            "q1_mean": float(current_q1.mean().item()),
            "q2_mean": float(current_q2.mean().item()),
        }

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_sizes": self.hidden_sizes,
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "target_q1": self.target_q1.state_dict(),
            "target_q2": self.target_q2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "q_optimizer": self.q_optimizer.state_dict(),
            "gamma": self.gamma,
            "tau": self.tau,
            "autotune": self.autotune,
            "fixed_alpha": self.fixed_alpha,
        }
        if (
            self.autotune
            and self.log_alpha is not None
            and self.alpha_optimizer is not None
        ):
            payload["log_alpha"] = self.log_alpha.detach().cpu()
            payload["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        torch.save(payload, Path(path))

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        self.q1.load_state_dict(payload["q1"])
        self.q2.load_state_dict(payload["q2"])
        self.target_q1.load_state_dict(payload["target_q1"])
        self.target_q2.load_state_dict(payload["target_q2"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.q_optimizer.load_state_dict(payload["q_optimizer"])

        if (
            self.autotune
            and self.log_alpha is not None
            and self.alpha_optimizer is not None
            and "log_alpha" in payload
        ):
            self.log_alpha.data.copy_(payload["log_alpha"].to(self.device))
            self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for source_param, target_param in zip(
                source.parameters(), target.parameters()
            ):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * source_param.data)
