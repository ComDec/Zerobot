from __future__ import annotations

import numpy as np


class PipetteProxyEnv:
    """A tiny proxy environment for pipette alignment, insertion, and pressing."""

    observation_dim = 7
    action_dim = 4

    def __init__(self, seed: int = 0, max_steps: int = 150) -> None:
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.action_low = -np.ones(self.action_dim, dtype=np.float32)
        self.action_high = np.ones(self.action_dim, dtype=np.float32)

        self.ee = np.zeros(3, dtype=np.float32)
        self.plunger = 0.0
        self.target_xy = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.done = False
        self.reset()

    def reset(self) -> np.ndarray:
        self.ee = np.array([0.0, 0.0, 0.25], dtype=np.float32)
        self.plunger = 0.0
        self.target_xy = self.rng.uniform(-0.08, 0.08, size=2).astype(np.float32)
        self.steps = 0
        self.done = False
        return self.obs()

    def obs(self) -> np.ndarray:
        aligned = float(np.linalg.norm(self.ee[:2] - self.target_xy) < 0.01)
        return np.concatenate(
            [
                self.ee,
                np.array([self.plunger], dtype=np.float32),
                self.target_xy,
                np.array([aligned], dtype=np.float32),
            ]
        ).astype(np.float32)

    def sample_random_action(self) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=self.action_dim).astype(np.float32)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, dict[str, float | bool]]:
        if self.done:
            raise RuntimeError("Episode finished. Call reset() before step().")

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_low, self.action_high)
        dx, dy, dz, dp = 0.01 * action

        self.ee += np.array([dx, dy, dz], dtype=np.float32)
        self.ee[:2] = np.clip(self.ee[:2], -0.15, 0.15)
        self.ee[2] = np.clip(self.ee[2], 0.0, 0.25)
        self.plunger = float(np.clip(self.plunger + dp, 0.0, 1.0))
        self.steps += 1

        xy_err = np.linalg.norm(self.ee[:2] - self.target_xy)
        inside_xy = xy_err < 0.01
        inserted = inside_xy and self.ee[2] < 0.04

        reward = -2.0 * xy_err - 0.2 * self.ee[2]
        if inside_xy:
            reward += 0.5
        if inserted:
            reward += 1.0

        success = inserted and self.plunger > 0.95
        truncated = self.steps >= self.max_steps
        if success:
            reward += 10.0

        self.done = bool(success or truncated)
        info: dict[str, float | bool] = {
            "xy_err": float(xy_err),
            "inserted": bool(inserted),
            "plunger": float(self.plunger),
            "success": bool(success),
            "truncated": bool(truncated),
        }
        return self.obs(), float(reward), self.done, info
