from __future__ import annotations

import numpy as np


def heuristic_policy(obs: np.ndarray) -> np.ndarray:
    x, y, z, p, tx, ty, _aligned = np.asarray(obs, dtype=np.float32)
    ex, ey = tx - x, ty - y

    if abs(ex) + abs(ey) > 0.01:
        return np.array([np.sign(ex), np.sign(ey), 0.0, 0.0], dtype=np.float32)

    if z > 0.03:
        return np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32)

    if p < 0.95:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    return np.zeros(4, dtype=np.float32)


def random_policy(rng: np.random.Generator, action_dim: int = 4) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
