from __future__ import annotations

import argparse

from hil_serl_tutorial.env import PipetteProxyEnv
from hil_serl_tutorial.rollout import evaluate_policy
from hil_serl_tutorial.sac import SACAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a saved SAC checkpoint.")
    parser.add_argument(
        "--checkpoint", type=str, default="hil_serl_tutorial/artifacts/sac_pipette.pt"
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--hidden-size", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    env = PipetteProxyEnv(seed=args.seed, max_steps=args.max_steps)
    agent = SACAgent(
        obs_dim=env.observation_dim,
        action_dim=env.action_dim,
        device=args.device,
        hidden_sizes=(args.hidden_size, args.hidden_size),
    )
    agent.load(args.checkpoint)
    metrics = evaluate_policy(
        env, lambda obs: agent.act(obs, deterministic=True), episodes=args.episodes
    )

    print("checkpoint evaluation")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
