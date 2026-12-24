"""test_rl - set-based reinforcement learning in Python: agents, environments, buffer, evaluation.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       30-November-2026
# Last update:   24-December-2026
# Reviewed:      ---

# CORA authors: Manuel Wendl
# CORA: nn/rl/agents/@agentRL/agentRL.m
# CORA: nn/rl/agents/@agentRL/train.m
# CORA: nn/rl/agents/@agentRL/benchmark.m
# CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m
# CORA: nn/rl/agents/agentDDPG.m
# CORA: nn/rl/agents/agentTD3.m
# CORA: nn/rl/agents/agentDDPG.m:saveobj
# CORA: nn/rl/agents/agentTD3.m:saveobj
# CORA: nn/rl/@actor/actor.m
# CORA: nn/rl/@actor/train.m
# CORA: nn/rl/@critic/critic.m
# CORA: nn/rl/@critic/train.m
# CORA: nn/rl/@critic/getPolicyGradient.m
# CORA: nn/rl/@buffer/buffer.m
# CORA: nn/rl/@buffer/fillBuffer.m
# CORA: nn/rl/@buffer/getRandomBatch.m
# CORA: nn/rl/@buffer/storeVisualData.m
# CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
# CORA: nn/rl/@ctrlEnvironment/reset.m
# CORA: nn/rl/@ctrlEnvironment/step.m
# CORA: nn/rl/functions/compareAgents.m
# CORA: nn/rl/functions/evaluateAgentsStatistically.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import pathlib
import tempfile
import unittest


try:
    import torch
except ImportError:  # numpy-only build
    raise unittest.SkipTest("needs torch") from None

import cora
import numpy as np
from cora.nn import Linear, NeuralNetwork, ReLU, Tanh


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class LineEnv(cora.nn.rl.Environment):
    """x' = x + 0.2 u on [-1, 1], reward -|x'|, 10 steps: any simulator is an Environment."""

    def __init__(self, device="cpu", envs=1, seed=1):
        super().__init__()
        self.device, self.envs = device, envs
        self.generator = torch.Generator().manual_seed(seed)

    def num_envs(self):
        return self.envs

    def observation_dim(self):
        # one observation
        return 1

    def action_dim(self):
        return 1

    def reset(self):
        self.t = 0
        self.x = (2 * torch.rand(self.envs, 1, generator=self.generator, dtype=torch.float64) - 1).to(
            self.device
        )
        return self.x.clone()

    # one step of the plant
    def step(self, action):
        self.x = self.x + 0.2 * action.to(self.x).clamp(-1, 1)
        self.t += 1
        done = torch.full((self.envs,), self.t >= 10, device=self.device)
        return self.x.clone(), -self.x.abs().squeeze(1), done, torch.zeros_like(done)


def network(sizes, activations, seed, device="cpu"):
    """A seeded network of the layer sizes, each linear layer followed by its activation (a layer
    object; None: none)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for (i, o), act in zip(zip(sizes[:-1], sizes[1:], strict=True), activations, strict=True):
        W, b = torch.randn(o, i, generator=g) / i**0.5, 0.1 * torch.randn(o, generator=g)
        out += [Linear(W.to(device), b.to(device))] + ([act] if act is not None else [])
    return NeuralNetwork(out)


# the agents of the tests
def agents(device, **options):
    return (
        network([1, 16, 1], [ReLU(), Tanh()], 2, device),
        network([2, 32, 1], [ReLU(), None], 3, device),
    )


def evaluate_return(agent, device):
    env = LineEnv(device, 50, 99)
    obs, total = env.reset(), 0.0
    for _ in range(10):
        obs, reward, _, _ = env.step(agent.act(obs).to(torch.float64))
        total += reward.mean().item()
    return total


# the options of the agents of the tests
OPTIONS = dict(
    batch_size=32,
    buffer_size=5000,
    gamma=0.9,
    tau=0.05,
    noise=0.05,
    exploration="gaussian",
    exploration_scale=0.3,
    actor_optim=cora.nn.OptimizerOptions.adam(2e-3),
    critic_optim=cora.nn.OptimizerOptions.adam(5e-3),
)


class Agents(unittest.TestCase):
    # DDPG and TD3 learn on every device
    def test_ddpg_and_td3_learn_on_every_device(self):
        # every device in turn
        for device in DEVICES:
            actor, critic = agents(device)
            for agent in (
                cora.nn.rl.DdpgAgent(actor, critic, device=device, **OPTIONS),
                cora.nn.rl.Td3Agent(actor, critic, critic, device=device, **OPTIONS),
            ):
                with self.subTest(agent=type(agent).__name__, device=device):
                    before = evaluate_return(agent, device)
                    history = agent.train(LineEnv(device, 1, 5), episodes=40)
                    # the return improves, and the history has one entry per episode
                    self.assertGreater(evaluate_return(agent, device), before + 2.0)
                    self.assertEqual(len(history["reward"]), 40)
                    self.assertEqual(agent.label, "PA-PC")

    def test_set_based_actor_and_critic_record_the_size_of_the_sets(self):
        actor, critic = agents("cpu")
        agent = cora.nn.rl.DdpgAgent(
            actor,
            critic,
            actor_method="set",
            critic_method="set",
            actor_omega=0.5,
            custom_backward=True,
            exact_backprop=False,
            **OPTIONS,
        )
        # the sizes of the sets are part of the history
        history = agent.train(LineEnv("cpu", 1, 5), episodes=10)
        self.assertNotEqual(history["actor_vol"][-1], 0.0)
        self.assertNotEqual(history["critic_vol"][-1], 0.0)
        center, generators = agent.act_set(torch.rand(4, 1))
        self.assertEqual(tuple(center.shape), (4, 1))
        self.assertEqual(generators.shape[0], 4)
        self.assertEqual(agent.label, "SA-SC-omega=0.5")

    def test_the_adversarial_actors_train(self):
        actor, critic = agents("cpu")
        # each baseline trains for a few episodes without a blow-up
        for kind in ("rand", "extreme", "naive", "grad"):
            with self.subTest(kind=kind):
                agent = cora.nn.rl.DdpgAgent(actor, critic, actor_method=kind, actor_samples=10, **OPTIONS)
                history = agent.train(LineEnv("cpu", 1, 5), episodes=6)
                self.assertTrue(all(abs(r) < 1e6 for r in history["reward"]))

    def test_a_seed_fixes_the_run_and_torch_s_generator_is_left_alone(self):
        actor, critic = agents("cpu")
        # torch's generator is read and restored around the runs
        torch.manual_seed(3)
        before = torch.rand(3)
        runs = []
        for seed in (1, 1, 2):
            agent = cora.nn.rl.Td3Agent(actor, critic, critic, seed=seed, **OPTIONS)
            runs.append(
                (agent.train(LineEnv("cpu", 1, 5), episodes=5)["reward"], agent.actor_network.layers[0].W)
            )
        # the global generator is untouched, and the seed fixes the run
        torch.manual_seed(3)
        self.assertTrue(torch.equal(before, torch.rand(3)))
        self.assertEqual(runs[0][0], runs[1][0])
        self.assertTrue(torch.equal(runs[0][1], runs[1][1]))
        self.assertNotEqual(runs[0][0], runs[2][0])

    def test_the_pieces_of_an_update_for_a_loop_of_one_s_own(self):
        actor, critic = agents("cpu")
        agent = cora.nn.rl.DdpgAgent(actor, critic, **OPTIONS)
        self.assertFalse(agent.ready())
        s = torch.rand(40, 1)
        agent.observe(s, torch.rand(40, 1), torch.randn(40), torch.rand(40, 1), torch.zeros(40))
        self.assertTrue(agent.ready())
        losses = agent.update()
        self.assertEqual(
            sorted(losses), ["actor_center", "actor_updated", "actor_vol", "critic_center", "critic_vol"]
        )
        # the exploration noise and the clamped action of one step
        noise = agent.next_exploration(torch.zeros(5, 1))
        self.assertEqual(tuple(noise.shape), (5, 1))
        action = agent.explore(s[:5], 10 * torch.ones(5, 1), 1.0)
        self.assertLessEqual(action.abs().max().item(), 1.0)
        # the targets of the temporal difference
        y = cora.nn.rl.td_target(
            torch.tensor([1.0, 2.0]), torch.tensor([0.0, 1.0]), torch.tensor([[10.0], [20.0]]), 0.9
        )
        self.assertEqual(y.flatten().tolist(), [10.0, 2.0])
        # the targets of the critic on a batch of the buffer
        targets = agent.target_values(agent.buffer.sample(8))
        self.assertEqual(targets.shape[0], 8)
        self.assertTrue(torch.isfinite(targets).all())

    def test_wrong_options_are_refused(self):
        actor, critic = agents("cpu")
        with self.assertRaisesRegex(cora.errors.WrongFieldValue, "no option 'bogus'"):
            cora.nn.rl.DdpgAgent(actor, critic, bogus=1)
        with self.assertRaisesRegex(cora.errors.WrongFieldValue, "set-based actor"):
            cora.nn.rl.DdpgAgent(actor, critic, critic_method="set")
        with self.assertRaisesRegex(cora.errors.WrongFieldValue, "actor_method"):
            # an unknown method
            cora.nn.rl.DdpgAgent(actor, critic, actor_method="fgsm")
        with self.assertRaises(cora.errors.OutOfDomain):
            cora.nn.rl.DdpgAgent(actor, critic, gamma=2.0)
        # a layer that has no matrix, as the first of the actor
        for first in (
            cora.nn.Gather([0], 1, np.zeros(1)),
            cora.nn.Conv2d(np.ones((1, 1, 1, 1)), np.zeros(1), [1, 1, 1]),
        ):
            plan = NeuralNetwork([first, ReLU(), Linear(np.ones((1, 1)), np.zeros(1))])
            with self.assertRaisesRegex(cora.errors.NotSupported, "dense layers in a chain"):
                cora.nn.rl.DdpgAgent(plan, critic)

    # a misspelled name is no silent default: it is refused and the closest name is suggested
    def test_a_misspelled_string_option_is_refused(self):
        actor, critic = agents("cpu")
        with self.assertRaisesRegex(cora.errors.WrongValue, "exploration.*gaussian"):
            cora.nn.rl.DdpgAgent(actor, critic, exploration="gausian")
        with self.assertRaisesRegex(cora.errors.WrongValue, "actor_optim|optimizer"):
            cora.nn.rl.DdpgAgent(actor, critic, actor_optim="admm")
        with self.assertRaisesRegex(cora.errors.WrongValue, "target_noise_on.*observation"):
            cora.nn.rl.Td3Agent(actor, critic, critic, target_noise_on="observaton")


class Environments(unittest.TestCase):
    def plant(self):
        return cora.dynamics.NonlinearSys(lambda x, u: [x[1], u[0]], 2, 1)

    # the control environment of the tests
    def env(self, **options):
        def reward(x, t):
            return -(x[:, -1, 0].abs() + 0.01 * x[:, -1, 1].abs())

        def collision(x):
            return (x[:, :, :2].abs() < 0.05).all(2).all(1)

        return cora.nn.rl.CtrlEnvironment(
            self.plant(),
            reward,
            collision,
            [-1.0, -2.0],
            [3.0, 2.0],
            dt=0.1,
            time_step=0.025,
            max_step=0.025,
            max_steps=3,
            **options,
        )

    # a step is the flow of the plant
    def test_a_step_is_the_flow_of_the_plant(self):
        env = self.env(initial="sup")
        env.reset()
        obs, reward, terminated, truncated = env.step(torch.tensor([[2.0]], dtype=torch.float64))
        self.assertAlmostEqual(obs[0, 0].item(), 3 + 2 * 0.1 + 2 * 0.01 / 2, places=12)
        self.assertAlmostEqual(obs[0, 1].item(), 2.2, places=12)
        self.assertAlmostEqual(
            reward[0].item(), -(obs[0, 0].abs() + 0.01 * obs[0, 1].abs()).item(), places=12
        )
        self.assertFalse(terminated[0].item() or truncated[0].item())
        self.assertEqual(env.step_number, 2)

    # the time limit and the initial states
    def test_the_time_limit_and_the_initial_states(self):
        env = self.env(initial="center", time_limit_terminal=False)
        self.assertEqual(env.reset().tolist(), [[1.0, 0.0]])
        zero = torch.zeros(1, 1, dtype=torch.float64)
        env.step(zero)
        env.step(zero)
        _, _, terminated, truncated = env.step(zero)
        self.assertTrue(truncated[0].item() and not terminated[0].item())
        many = self.env(initial="uniform", num_envs=40)
        starts = many.reset()
        self.assertTrue((starts[:, 0] >= -1).all() and (starts[:, 0] <= 3).all())
        with self.assertRaises(cora.errors.WrongFieldValue):
            self.env(initial="middle")

    # the set-valued step and the benchmark
    def test_the_set_valued_step_and_the_benchmark(self):
        weights = torch.tensor([1.0, 0.01, 0.0], dtype=torch.float64)

        def set_reward(R):
            last = R.time_point[-1]
            # the directions on the device of the sets
            d = weights.to(last.center.device)
            return -max(abs(float(last.support_function(d))), abs(float(last.support_function(-d))))

        # the reach of the plant for the set-valued step
        env = self.env(initial="inf", set_reward=set_reward, set_collision=lambda R: False)
        agent = cora.nn.rl.DdpgAgent(
            network([2, 8, 1], [ReLU(), Tanh()], 2), network([3, 8, 1], [ReLU(), None], 3), noise=0.1
        )
        state = env.initial_set("inf")
        action = cora.sets.Zonotope(
            torch.tensor([1.0], dtype=torch.float64), torch.zeros(0, 1, dtype=torch.float64)
        )
        # one set-valued step from the initial set
        next_state, reward, done, reach, failed = env.step_set(state, action, 1)
        self.assertFalse(failed)
        self.assertEqual(next_state.dim, 2)
        self.assertLess(reward, 0)
        self.assertFalse(done)
        # a plant that blows up: the reach fails, CORA's reward -1e8 and the end of the episode, flagged
        blowup = cora.dynamics.NonlinearSys(
            lambda x, u: [10 * x[1] * x[1] * x[0] + u[0], 50 * x[0] * x[0] * x[1]], 2, 1
        )
        bad = cora.nn.rl.CtrlEnvironment(
            blowup, lambda x, t: -x[:, -1, 0].abs(), lambda x: x[:, :, 0] > 1e9, [-3.0, -3.0], [3.0, 3.0],
            dt=0.5, time_step=0.25, max_step=0.25, max_steps=3, set_reward=lambda R: -1.0,
            set_collision=lambda R: False,
        )
        wide = cora.sets.Zonotope(torch.zeros(2, dtype=torch.float64), 3 * torch.eye(2, dtype=torch.float64))
        _, bad_reward, bad_done, _, bad_failed = bad.step_set(wide, action, 1)
        self.assertEqual((bad_reward, bad_done, bad_failed), (-1e8, True, True))
        zero = agent.benchmark(env, 0.0)
        big = agent.benchmark(env, 0.3)
        self.assertLessEqual(big["reward"], zero["reward"] + 1e-6)
        self.assertEqual(set(zero), {"reach", "reward", "failed", "reward_adv_naive", "reward_adv_grad"})
        table = cora.nn.rl.compare_agents([agent], env, [0.0, 0.1])
        self.assertEqual(table["labels"], ["PA-PC"])
        self.assertAlmostEqual(table["reward"][0][0], zero["reward"], places=9)
        self.assertEqual(table["failed"], [[False, False]])


class Buffer(unittest.TestCase):
    # the ring with seeded whole samples
    def test_a_ring_with_seeded_whole_samples(self):
        buffer = cora.nn.rl.ReplayBuffer(10, 2, 1, device="cpu", seed=3)
        with self.assertRaises(cora.errors.WrongValue):
            buffer.sample(2)
        i = torch.arange(4, dtype=torch.float32)
        buffer.add(torch.stack([i, i], 1), -i.unsqueeze(1), i, torch.stack([i + 0.5, i + 0.5], 1), i % 2)
        # the stored rows are sampled with replacement
        self.assertEqual(len(buffer), 4)
        batch = buffer.sample(16)
        self.assertTrue(torch.equal(batch["state"][:, 0], batch["reward"]))
        self.assertTrue(torch.equal(batch["action"][:, 0], -batch["reward"]))
        j = torch.arange(4, 12, dtype=torch.float32)
        buffer.add(torch.stack([j, j], 1), -j.unsqueeze(1), j, torch.stack([j + 0.5, j + 0.5], 1), j % 2)
        self.assertEqual((len(buffer), buffer.position), (10, 2))
        self.assertGreaterEqual(buffer.sample(300)["reward"].min().item(), 2.0)
        # the visual data of an episode is appended to it
        buffer.store_visual(torch.zeros(2, 2), 1)
        buffer.store_visual(torch.ones(3, 2), 1)
        buffer.store_visual(torch.ones(1, 2), 4)
        self.assertEqual(buffer.visual_episodes, [1, 4])
        self.assertEqual(buffer.visual_data[0].shape[0], 5)
        buffer.reset()
        self.assertEqual(len(buffer), 0)


class SaveLoad(unittest.TestCase):
    # a saved agent loads to one that acts, evaluates and trains on as the saved one
    def test_a_loaded_agent_acts_and_trains_on_as_the_saved_one(self):
        actor, critic = agents("cpu")
        made = (
            lambda: cora.nn.rl.DdpgAgent(actor, critic, actor_method="set", critic_method="set", **OPTIONS),
            lambda: cora.nn.rl.Td3Agent(
                actor, critic, critic, policy_delay=2, target_noise_on="action", **OPTIONS
            ),
        )
        for make in made:
            agent = make()
            agent.train(LineEnv("cpu", 1, 5), episodes=4)
            with self.subTest(agent=type(agent).__name__), tempfile.TemporaryDirectory() as folder:
                path = pathlib.Path(folder) / "agent.pt"
                agent.save(path, buffer=True)
                loaded = cora.nn.rl.Agent.load(path)
                self.assertIs(type(loaded), type(agent))
                self.assertEqual(len(loaded.buffer), len(agent.buffer))
                # the same actions and the same return
                obs = torch.rand(32, 1, generator=torch.Generator().manual_seed(4)) * 2 - 1
                self.assertTrue(torch.equal(agent.act(obs), loaded.act(obs)))
                self.assertEqual(evaluate_return(agent, "cpu"), evaluate_return(loaded, "cpu"))
                # the same updates on the saved buffer, then the same training
                for _ in range(3):
                    self.assertEqual(agent.update(), loaded.update())
                first = agent.train(LineEnv("cpu", 1, 7), episodes=2)
                second = loaded.train(LineEnv("cpu", 1, 7), episodes=2)
                self.assertEqual(first["reward"], second["reward"])
                self.assertTrue(torch.equal(agent.act(obs), loaded.act(obs)))
                # without the buffer, on the device asked for
                agent.save(str(path))
                bare = cora.nn.rl.Agent.load(str(path), device="cpu")
                self.assertEqual(len(bare.buffer), 0)
                self.assertTrue(torch.equal(agent.act(obs), bare.act(obs)))

    def test_a_file_that_is_not_an_agent_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "junk.pt"
            path.write_text("not an agent")
            with self.assertRaises(cora.errors.WrongValue):
                cora.nn.rl.Agent.load(path)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
