"""test_rl_gymnasium - a Gymnasium environment as an environment of the agents (skipped without gymnasium).
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the adapter has no CORA original; CORA's environment is the ctrlEnvironment

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest


try:
    import torch
except ImportError:  # numpy-only build
    raise unittest.SkipTest("needs torch") from None

import cora
from cora.nn import Linear, NeuralNetwork, ReLU, Tanh


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")
try:
    import gymnasium
except ImportError:  # Gymnasium is optional
    raise unittest.SkipTest("needs gymnasium (pip install gymnasium)") from None


def network(sizes, activations, seed):
    """A seeded network of the layer sizes, each linear layer followed by its activation (a layer
    object; None: none)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for (i, o), act in zip(zip(sizes[:-1], sizes[1:], strict=True), activations, strict=True):
        out.append(Linear(torch.randn(o, i, generator=g) / i**0.5, 0.1 * torch.randn(o, generator=g)))
        out += [act] if act is not None else []
    return NeuralNetwork(out)


class Adapter(unittest.TestCase):
    def test_the_spaces_the_scaling_of_the_actions_and_the_time_limit(self):
        env = cora.nn.rl.GymEnvironment(gymnasium.make("Pendulum-v1", max_episode_steps=5), seed=0)
        self.assertEqual((env.observation_dim(), env.action_dim(), env.num_envs()), (3, 1, 1))
        obs = env.reset()
        self.assertEqual(tuple(obs.shape), (1, 3))
        # the actor's 1 is the action space's upper bound
        reference = gymnasium.make("Pendulum-v1", max_episode_steps=5)
        reference.reset(seed=0)
        want = reference.step(reference.action_space.high)[1]
        reward = env.step(torch.ones(1, 1))[1]
        self.assertAlmostEqual(reward.item(), float(want), places=5)
        for _ in range(3):
            _, _, terminated, truncated = env.step(torch.zeros(1, 1))
        self.assertFalse(terminated.any().item() or truncated.any().item())
        _, _, terminated, truncated = env.step(torch.zeros(1, 1))
        self.assertTrue(truncated.all().item() and not terminated.any().item())

    # several environments
    def test_several_environments_by_an_id_and_a_factory(self):
        for source in ("Pendulum-v1", lambda: gymnasium.make("Pendulum-v1")):
            env = cora.nn.rl.GymEnvironment(source, num_envs=3, seed=1)
            self.assertEqual(tuple(env.reset().shape), (3, 3))
            obs, reward, terminated, _ = env.step(torch.zeros(3, 1))
            self.assertEqual(
                (tuple(obs.shape), tuple(reward.shape), tuple(terminated.shape)), ((3, 3), (3,), (3,))
            )
        with self.assertRaisesRegex(ValueError, "several copies"):
            cora.nn.rl.GymEnvironment(gymnasium.make("Pendulum-v1"), num_envs=2)

    def test_a_discrete_action_space_is_refused(self):
        with self.assertRaisesRegex(TypeError, "Box"):
            cora.nn.rl.GymEnvironment("CartPole-v1")

    def test_the_observations_can_be_mapped_to_the_unit_box(self):
        env = cora.nn.rl.GymEnvironment("Pendulum-v1", seed=0, normalize_observation=True)
        obs = env.reset()
        self.assertLessEqual(obs.abs().max().item(), 1.0)
        # the velocity of the pendulum, 8 at most, is divided by it
        raw = cora.nn.rl.GymEnvironment("Pendulum-v1", seed=0).reset()
        self.assertAlmostEqual(obs[0, 2].item() * 8, raw[0, 2].item(), places=6)

    def test_agents_train_on_it_point_based_and_with_set_based_networks(self):
        pendulum = gymnasium.make("Pendulum-v1", max_episode_steps=30)
        env = cora.nn.rl.GymEnvironment(pendulum, seed=0, normalize_observation=True)
        actor = network([3, 8, 1], [ReLU(), Tanh()], 1)
        critic = network([4, 8, 1], [ReLU(), None], 2)
        options = dict(batch_size=16, noise=0.05, seed=0)
        for agent in (
            cora.nn.rl.DdpgAgent(actor, critic, **options),
            cora.nn.rl.Td3Agent(actor, critic, critic, actor_method="set", critic_method="set", **options),
        ):
            history = agent.train(env, episodes=3)
            self.assertEqual(len(history["reward"]), 3)
            self.assertTrue(all(abs(r) < 1e5 for r in history["reward"]))
        # a seed gives the same run
        runs = [
            cora.nn.rl.DdpgAgent(actor, critic, **options).train(
                cora.nn.rl.GymEnvironment(gymnasium.make("Pendulum-v1", max_episode_steps=30), seed=0),
                episodes=2,
            )["reward"]
            for _ in range(2)
        ]
        self.assertEqual(runs[0], runs[1])
        # the attacks of the evaluation stay in the ball
        obs = torch.rand(5, 3)
        for kind in ("rand", "extreme", "naive", "grad"):
            attacked = cora.nn.rl.DdpgAgent(actor, critic, **options).attack(obs, kind, 0.1, 20)
            self.assertLessEqual((attacked - obs).abs().max().item(), 0.1 + 1e-6)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
