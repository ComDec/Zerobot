from __future__ import annotations

import argparse

import numpy as np

from hil_serl_tutorial.env import PipetteProxyEnv
from hil_serl_tutorial.policies import random_policy
from hil_serl_tutorial.rollout import evaluate_policy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a random policy on the proxy env."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=150)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    env = PipetteProxyEnv(seed=args.seed, max_steps=args.max_steps)
    rng = np.random.default_rng(args.seed + 100)
    metrics = evaluate_policy(
        env, lambda _obs: random_policy(rng), episodes=args.episodes
    )

    print("random policy diagnostics")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
