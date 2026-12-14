"""example_neural_network_rl_03_gymnasium - set-based reinforcement learning on a Gymnasium environment

Any `gymnasium.Env` with a continuous action space is an environment of CORA.cpp's agents:
`GymEnvironment("Pendulum-v1")` wraps it, scaling the actor's actions in [-1, 1] to the action space
and the observations to [-1, 1]. A Gymnasium environment is a black box, so its dynamics have no
set-valued version: set-based training applies to the networks only, as in the paper, mapping the noise
ball around an observed state through the actor (SetActor) and the critic (SetCritic), with the point
dynamics of the environment unchanged. This example trains TD3 on Pendulum-v1, point-based and with a
set-based actor, and compares the returns when the observation is attacked within a ball of radius
epsilon (the naive attack of Pattanaik et al.: the least valued of 50 samples). Needs gymnasium
(pip install gymnasium); without it the example says so and ends. The default is 24 episodes of 100
steps; --paper trains 150 episodes of 200 steps, the full Pendulum-v1.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_rl_03_gymnasium.py [--paper] [--device cuda]

Outputs:
          the return of the last training episodes, and the return under attack per epsilon

See also: example_neural_network_rl_01_quadrocopter, docs/nn_rl.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   01-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

import torch
from cora.nn import NeuralNetwork, OptimizerOptions, ReLU, Tanh
from cora.nn.rl import GymEnvironment, Td3Agent
from cora.nn.rl.gymnasium_adapter import gymnasium_available


# Parameters ---------------------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--paper", action="store_true", help="150 episodes of 200 steps instead of 24 of 100")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()
episodes = 150 if args.paper else 24
steps = 200 if args.paper else 100



def glorot_network(sizes, activations, seed):
    """Dense layers with Glorot-uniform weights and zero biases.
    activations holds the layer after each linear one (none after the output's identity)."""
    generator = torch.Generator().manual_seed(seed)
    layers = [((2 * torch.rand(o, i, generator=generator) - 1) * (6 / (i + o)) ** 0.5, torch.zeros(o))
              for i, o in zip(sizes[:-1], sizes[1:], strict=True)]
    net = []
    for k, layer in enumerate(layers):
        net += [layer, *activations[k:k + 1]]
    return NeuralNetwork(net)


def attacked_return(agent, env, epsilon, runs=3):
    """The mean return of the actor's actions on observations attacked within the ball of radius epsilon."""
    total = 0.0
    for _ in range(runs):
        obs, done, returns = env.reset(), False, 0.0
        while not done:
            seen = agent.attack(obs, "naive", epsilon, 50) if epsilon > 0 else obs
            obs, reward, terminated, truncated = env.step(agent.act(seen).to(torch.float64))
            returns += reward.item()
            done = bool(terminated.any() or truncated.any())
        total += returns
    return total / runs


if not gymnasium_available():
    print("gymnasium is not installed (pip install gymnasium): nothing to do")
else:
    import gymnasium

    pendulum = gymnasium.make("Pendulum-v1", max_episode_steps=steps)
    env = GymEnvironment(pendulum, seed=0, normalize_observation=True, device=args.device)


    # Agents ---------------------------------------------------------------------------------------

    actor = glorot_network([3, 64, 64, 1], [ReLU(), ReLU(), Tanh()], 1)
    critic1 = glorot_network([4, 64, 64, 1], [ReLU(), ReLU()], 2)
    critic2 = glorot_network([4, 64, 64, 1], [ReLU(), ReLU()], 3)
    options = dict(gamma=0.98, tau=0.01, batch_size=64, exploration="gaussian", exploration_scale=0.2,
                   target_noise=0.2, noise=0.05, device=args.device, seed=0, actor_optim=OptimizerOptions.adam(2e-3),
                   critic_optim=OptimizerOptions.adam(2e-3), policy_delay=2)
    agents = {"PA-PC": Td3Agent(actor, critic1, critic2, **options),
              # the lines held: the exact gradient of the log size saturates tanh (docs/nn_rl.md)
              "SA-PC": Td3Agent(actor, critic1, critic2, actor_method="set", actor_omega=0.5,
                                exact_backprop=False, **options)}


    # Training -------------------------------------------------------------------------------------

    for name, agent in agents.items():
        history = agent.train(env, episodes=episodes)
        print(f"{name}: {episodes} episodes in {history['train_time']:.1f}s, return of the last 5 episodes "
              f"{sum(history['reward'][-5:]) / 5:.0f}")


    # Evaluation -----------------------------------------------------------------------------------

    print(f"\n{'agent':<6} " + " ".join(f"eps={e:<6}" for e in (0.0, 0.05, 0.1)))
    for name, agent in agents.items():
        print(f"{name:<6} " + " ".join(f"{attacked_return(agent, env, e):<10.0f}" for e in (0.0, 0.05, 0.1)))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
