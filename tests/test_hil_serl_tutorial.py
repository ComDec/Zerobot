from __future__ import annotations

import unittest

from hil_serl_tutorial.env import PipetteProxyEnv
from hil_serl_tutorial.policies import heuristic_policy
from hil_serl_tutorial.replay_buffer import ReplayBuffer
from hil_serl_tutorial.sac import SACAgent


class TutorialCodeTests(unittest.TestCase):
    def test_reset_shape(self) -> None:
        env = PipetteProxyEnv(seed=0)
        obs = env.reset()
        self.assertEqual(obs.shape, (7,))

    def test_heuristic_policy_solves_proxy_task(self) -> None:
        env = PipetteProxyEnv(seed=42)
        obs = env.reset()

        done = False
        info = {}
        for _ in range(env.max_steps):
            obs, _reward, done, info = env.step(heuristic_policy(obs))
            if done:
                break

        self.assertTrue(done)
        self.assertTrue(info["success"])

    def test_replay_buffer_shapes(self) -> None:
        env = PipetteProxyEnv(seed=1)
        buffer = ReplayBuffer(
            obs_dim=env.observation_dim, action_dim=env.action_dim, capacity=32, seed=0
        )
        obs = env.reset()

        for _ in range(16):
            action = env.sample_random_action()
            next_obs, reward, done, _info = env.step(action)
            buffer.add(obs, action, reward, next_obs, float(done))
            obs = env.reset() if done else next_obs

        batch = buffer.sample(8)
        self.assertEqual(batch["obs"].shape, (8, 7))
        self.assertEqual(batch["actions"].shape, (8, 4))
        self.assertEqual(batch["rewards"].shape, (8, 1))
        self.assertEqual(batch["next_obs"].shape, (8, 7))
        self.assertEqual(batch["dones"].shape, (8, 1))

    def test_sac_update_runs(self) -> None:
        env = PipetteProxyEnv(seed=2)
        buffer = ReplayBuffer(
            obs_dim=env.observation_dim, action_dim=env.action_dim, capacity=128, seed=0
        )
        obs = env.reset()

        for _ in range(80):
            action = env.sample_random_action()
            next_obs, reward, done, _info = env.step(action)
            buffer.add(obs, action, reward, next_obs, float(done))
            obs = env.reset() if done else next_obs

        agent = SACAgent(
            obs_dim=env.observation_dim, action_dim=env.action_dim, device="cpu"
        )
        metrics = agent.update(buffer.sample(32))
        self.assertIn("critic_loss", metrics)
        self.assertIn("actor_loss", metrics)
        self.assertIn("alpha", metrics)


if __name__ == "__main__":
    unittest.main()
