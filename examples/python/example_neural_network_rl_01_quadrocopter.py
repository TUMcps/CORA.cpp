"""example_neural_network_rl_01_quadrocopter - point-based and set-based DDPG on the 1D quadrocopter

CORA's benchmark of set-based reinforcement learning (Wendl, Koller, Ladner, Althoff, TMLR 2026): a
quadrocopter that moves along one axis (x1' = x2, x2' = (u + 1) / (2 m) - g) is to be held at the origin
by a network that sees its position and velocity. A point-based agent (PA-PC) and an agent with set-based
actor and critic (SA-SC, omega 0.5) train on the same environment from the same initial weights;
afterwards both are evaluated against perturbations of the observation of radius epsilon: the lower
bound of the return from the reachable sets of the closed loop (the actor maps the noise ball to a set
of actions), and the returns under the naive and the gradient attack of Pattanaik et al. The default is a
short run (60 episodes, smaller networks, about 20 seconds); --paper runs the 300 episodes and the
networks of CORA's example; --device cuda trains on the GPU; --save writes the training curves.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_rl_01_quadrocopter.py [--paper] [--device cuda] [--save FILE]

Outputs:
          the training returns, per perturbation and agent the lower bound and the attacked returns

See also: example_neural_network_rl_02_pendulum, example_neural_network_rl_03_gymnasium
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   01-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

import torch
from cora.dynamics import NonlinearSys
from cora.nn import NeuralNetwork, ReLU, Tanh
from cora.nn.rl import CtrlEnvironment, DdpgAgent, compare_agents


parser = argparse.ArgumentParser()
parser.add_argument("--paper", action="store_true", help="the 300 episodes and networks of CORA's example")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--save", metavar="FILE", help="write the training curves instead of showing them")
args = parser.parse_args()
episodes = 300 if args.paper else 60
widths = (64, 32) if args.paper else (32, 16)


# Environment --------------------------------------------------------------------------------------

m, g = 0.05, 9.81
plant = NonlinearSys(lambda x, u: [x[1], (u[0] + 1) / (2 * m) - g], 2, 1)


def reward(x, t):
    """Minus the distance and a little of the velocity at the end of a control step."""
    return -(x[:, -1, 0].abs() + 0.01 * x[:, -1, 1].abs())


def collision(x):
    """The goal (CORA's collision check): position and velocity within 0.05 at all sampled times."""
    return (x[:, :, :2].abs() < 0.05).all(dim=2).all(dim=1)


w = torch.tensor([1.0, 0.01, 0.0], dtype=torch.float64)


def set_reward(R):
    """The worst case of x1 + 0.01 x2 over the reachable set at the end of the step."""
    last = R.time_point[-1]
    d = w.to(last.center.device)  # the sets are on the environment's device
    return -max(abs(float(last.support_function(d))), abs(float(last.support_function(-d))))


def set_collision(R):
    return float(R.time_point[0].center.norm()) < 0.05


env = CtrlEnvironment(plant, reward, collision, [-4.0, 0.0], [4.0, 0.0], initial="symmetric", dt=0.1,
                      time_step=0.05, max_step=0.05, max_steps=30, device=args.device, set_reward=set_reward,
                      set_collision=set_collision)


# Agents -------------------------------------------------------------------------------------------

def glorot_network(sizes, activations, seed):
    """Dense layers with CORA's glorot initialization (zero biases), as the C++ example's.
    activations holds the layer after each linear one (none after the output's identity)."""
    layers = [(torch.zeros(o, i), torch.zeros(o)) for i, o in zip(sizes[:-1], sizes[1:], strict=True)]
    net = []
    for k, layer in enumerate(layers):
        net += [layer, *activations[k:k + 1]]
    return NeuralNetwork(net).init_weights("glorot", seed)


actor = glorot_network([2, *widths, 1], [ReLU(), ReLU(), Tanh()], 1)
critic = glorot_network([3, *widths, 1], [ReLU(), ReLU()], 2)
options = dict(gamma=0.99, tau=0.005, batch_size=64, noise=0.1, exploration="ou", exploration_scale=0.2,
               device=args.device)
agents = {"PA-PC": DdpgAgent(actor, critic, **options),
          # the lines held: the exact gradient of the log size saturates tanh (docs/nn_rl.md)
          "SA-SC": DdpgAgent(actor, critic, actor_method="set", critic_method="set", actor_omega=0.5,
                             exact_backprop=False, **options)}


# Training -----------------------------------------------------------------------------------------

histories = {}
for name, agent in agents.items():
    histories[name] = agent.train(env, episodes=episodes)
    print(f"{name:<6} {episodes} episodes in {histories[name]['train_time']:5.1f}s, return of the last 10 "
          f"episodes {sum(histories[name]['reward'][-10:]) / 10:8.2f}")


# Evaluation ---------------------------------------------------------------------------------------

epsilons = [0.0, 0.05, 0.1]
table = compare_agents(list(agents.values()), env, epsilons)
print(f"\n{'agent':<6} {'epsilon':>7} {'lower bound':>12} {'naive attack':>12} {'grad attack':>12}")
for k, name in enumerate(agents):
    for e, epsilon in enumerate(epsilons):
        print(f"{name:<6} {epsilon:7.2f} {table['reward'][k][e]:12.2f} {table['reward_adv_naive'][k][e]:12.2f} "
              f"{table['reward_adv_grad'][k][e]:12.2f}")


# Visualization ------------------------------------------------------------------------------------

if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.figure(figsize=(6, 3.5))
for name, history in histories.items():
    plt.plot(history["reward"], label=name)
plt.xlabel("episode")
plt.ylabel("return during training")
plt.legend()
if args.save:
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
