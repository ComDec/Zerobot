from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from hil_serl_tutorial.env import PipetteProxyEnv
from hil_serl_tutorial.replay_buffer import ReplayBuffer
from hil_serl_tutorial.rollout import evaluate_policy
from hil_serl_tutorial.sac import SACAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a minimal SAC agent on the proxy env."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--total-steps", type=int, default=6000)
    parser.add_argument("--start-steps", type=int, default=800)
    parser.add_argument("--update-after", type=int, default=800)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=int, default=50000)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="hil_serl_tutorial/artifacts/sac_pipette.pt",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = PipetteProxyEnv(seed=args.seed, max_steps=args.max_steps)
    replay = ReplayBuffer(
        env.observation_dim, env.action_dim, capacity=args.replay_size, seed=args.seed
    )
    agent = SACAgent(
        obs_dim=env.observation_dim,
        action_dim=env.action_dim,
        device=args.device,
        hidden_sizes=(args.hidden_size, args.hidden_size),
    )

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    obs = env.reset()
    episode_return = 0.0
    episode_length = 0
    episode_index = 0
    last_update_metrics: dict[str, float] = {}

    for step in range(1, args.total_steps + 1):
        if step <= args.start_steps:
            action = env.sample_random_action()
        else:
            action = agent.act(obs, deterministic=False)

        next_obs, reward, done, info = env.step(action)
        replay.add(obs, action, reward, next_obs, float(done))

        obs = next_obs
        episode_return += reward
        episode_length += 1

        if (
            step >= args.update_after
            and replay.size >= args.batch_size
            and step % args.update_every == 0
        ):
            for _ in range(args.gradient_steps):
                last_update_metrics = agent.update(replay.sample(args.batch_size))

        if done:
            episode_index += 1
            print(
                f"train episode={episode_index:03d} step={step:05d} "
                f"return={episode_return:8.3f} len={episode_length:03d} success={info['success']}"
            )
            obs = env.reset()
            episode_return = 0.0
            episode_length = 0

        if step % args.eval_every == 0:
            eval_env = PipetteProxyEnv(
                seed=args.seed + 1000 + step, max_steps=args.max_steps
            )
            eval_metrics = evaluate_policy(
                eval_env,
                lambda eval_obs: agent.act(eval_obs, deterministic=True),
                episodes=args.eval_episodes,
            )
            alpha_value = last_update_metrics.get(
                "alpha", float(agent.alpha.detach().cpu().item())
            )
            print(
                f"eval step={step:05d} avg_return={eval_metrics['avg_return']:8.3f} "
                f"success_rate={eval_metrics['success_rate']:.3f} "
                f"avg_length={eval_metrics['avg_length']:.1f} alpha={alpha_value:.4f}"
            )
            agent.save(checkpoint_path)

    agent.save(checkpoint_path)
    print(f"saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
