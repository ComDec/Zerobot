from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from hil_serl_tutorial.env import PipetteProxyEnv

PolicyFn = Callable[[np.ndarray], np.ndarray]


def run_episode(env: PipetteProxyEnv, policy: PolicyFn) -> dict[str, Any]:
    obs = env.reset()
    episode_return = 0.0
    steps = 0
    last_info: dict[str, Any] = {}

    while True:
        action = policy(obs)
        obs, reward, done, info = env.step(action)
        episode_return += reward
        steps += 1
        last_info = info
        if done:
            break

    return {
        "return": float(episode_return),
        "steps": steps,
        "success": bool(last_info.get("success", False)),
        "final_xy_err": float(last_info.get("xy_err", 0.0)),
        "final_plunger": float(last_info.get("plunger", 0.0)),
    }


def evaluate_policy(
    env: PipetteProxyEnv, policy: PolicyFn, episodes: int
) -> dict[str, float]:
    returns: list[float] = []
    lengths: list[int] = []
    successes = 0
    final_xy_errors: list[float] = []

    for _ in range(episodes):
        episode = run_episode(env, policy)
        returns.append(episode["return"])
        lengths.append(episode["steps"])
        successes += int(episode["success"])
        final_xy_errors.append(episode["final_xy_err"])

    return {
        "avg_return": float(np.mean(returns)),
        "avg_length": float(np.mean(lengths)),
        "success_rate": float(successes / episodes),
        "avg_final_xy_err": float(np.mean(final_xy_errors)),
    }
