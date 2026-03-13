from __future__ import annotations

import argparse

from hil_serl_tutorial.env import PipetteProxyEnv
from hil_serl_tutorial.policies import heuristic_policy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the tutorial heuristic policy.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--print-every", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    env = PipetteProxyEnv(seed=args.seed, max_steps=args.max_steps)
    obs = env.reset()

    for step in range(args.max_steps):
        action = heuristic_policy(obs)
        obs, reward, done, info = env.step(action)
        if step % args.print_every == 0:
            print(f"step={step:03d} reward={reward:7.3f} info={info}")
        if done:
            print(f"finished step={step:03d} success={info['success']} info={info}")
            break


if __name__ == "__main__":
    main()
