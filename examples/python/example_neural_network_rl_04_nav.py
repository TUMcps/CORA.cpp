"""example_neural_network_rl_04_nav - does set-based training give a controller that can be verified

The navigation task NAV of the ARCH-COMP AINNCS category (CORA's example_neuralNet_reach_11_NAV):
a robot x' = (x3 cos x4, x3 sin x4, u1, u2) starts in [2.9, 3.1]^2 at rest, must be in the goal
[-0.5, 0.5]^2 at t = 6 and never in the obstacle [1, 2]^2. A point-based and a set-based DDPG
agent train on it from the same weights; then NeurNetContrSys.verify checks each trained
controller, and the shipped network of Wendl et al. (set-trained) is verified as a reference.
The seed 8 was chosen to show the contrast (set-based verified, point-based not); the results vary
across seeds (docs/nn_rl.md has the rates). --paper trains longer and verifies deeper; --device cuda
trains on the GPU. The verdicts are from the CPU: on CUDA the runs differ, as RL amplifies last-bit
floating point differences between devices (seed 8: both falsified there).

Syntax:
          PYTHONPATH=build python example_neural_network_rl_04_nav.py [--paper] [--seed 8]

Outputs:
          per agent the return, the verdict, the training and the verification time

See also: example_neural_network_rl_01_quadrocopter, benchmark_neur_net_contr_reach_nav

References:
   [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
       set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   01-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from cora import CORAError, Rng
from cora.dynamics import NeurNetContrSys, NonlinearSys
from cora.nn import Layer, Linear, NeuralNetwork, OptimizerOptions, ReLU, Tanh
from cora.nn.rl import CtrlEnvironment, DdpgAgent
from cora.sets import Polytope, Zonotope
from cora.specification import Specification
from cora.tensor import cos, sin


parser = argparse.ArgumentParser()
parser.add_argument("--paper", action="store_true", help="300 episodes, 64-64 networks, split to depth 9")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
# the seed was chosen to show the contrast; the results vary across seeds
parser.add_argument("--seed", type=int, default=8, help="seed of the weights, the noise and the starts")
args = parser.parse_args()
episodes = 300 if args.paper else 100
depth = 9 if args.paper else 4
width = 64 if args.paper else 32


# Environment --------------------------------------------------------------------------------------

plant = NonlinearSys(lambda x, u: [x[2] * cos(x[3]), x[2] * sin(x[3]), u[0], u[1]], 4, 2)


def inside(x):
    """The position is in the obstacle [1, 2]^2 at a sampled time (N, T, n) -> (N, T)."""
    return ((x[:, :, :2] >= 1.0) & (x[:, :, :2] <= 2.0)).all(dim=2)


def reward(x, t):
    """The progress to the goal in the step, a bonus in the goal, a penalty in the obstacle."""
    first, last = x[:, 0, :2], x[:, -1, :2]
    goal = (last.abs() <= 0.5).all(dim=1).to(x.dtype)
    hit = inside(x).any(dim=1).to(x.dtype)
    progress = first.norm(dim=1) - last.norm(dim=1)
    return 5.0 * progress - 0.05 * last.norm(dim=1) + goal - 20.0 * hit


def collision(x):
    return inside(x).any(dim=1)


env = CtrlEnvironment(plant, reward, collision, [2.9, 2.9, 0.0, 0.0], [3.1, 3.1, 0.0, 0.0], initial="uniform",
                      dt=0.2, time_step=0.1, max_step=0.1, max_steps=30, num_envs=8, seed=args.seed,
                      device=args.device)


# Agents -------------------------------------------------------------------------------------------

def glorot_network(sizes, activations, seed):
    """Dense layers with Glorot-uniform weights and zero biases (the default of MATLAB's networks).
    activations holds the layer after each linear one (none after the output's identity)."""
    generator = torch.Generator().manual_seed(seed)
    layers = [((2 * torch.rand(o, i, generator=generator) - 1) * (6 / (i + o)) ** 0.5, torch.zeros(o))
              for i, o in zip(sizes[:-1], sizes[1:], strict=True)]
    net = []
    for k, layer in enumerate(layers):
        net += [layer, *activations[k:k + 1]]
    return NeuralNetwork(net)


actor = glorot_network([4, width, width, 2], [ReLU(), ReLU(), Tanh()], args.seed)
critic = glorot_network([6, width, width, 1], [ReLU(), ReLU()], args.seed + 1)
options = dict(gamma=0.95, tau=0.01, batch_size=64, noise=0.1, exploration="gaussian", exploration_scale=0.3,
               exploration_decay=0.97, actor_optim=OptimizerOptions.adam(1e-3), device=args.device, seed=args.seed)
agents = {"PA-PC": DdpgAgent(actor, critic, **options),
          "SA-SC": DdpgAgent(actor, critic, actor_method="set", critic_method="set", actor_omega=0.5,
                          actor_eta=0.003, critic_eta=0.0003, exact_backprop=False, **options)}


# Verification -------------------------------------------------------------------------------------

def box(lo, hi):
    """The zonotope of the interval [lo, hi]."""
    lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
    return Zonotope((lo + hi) / 2, np.diag((hi - lo) / 2))


def halfspaces(lo, hi):
    """The interval [lo, hi] (infinite bounds left out) as a polytope."""
    rows, rhs = [], []
    for i in range(len(lo)):
        for sign, bound in ((1.0, hi[i]), (-1.0, -lo[i])):
            if np.isfinite(bound):
                rows.append(sign * np.eye(len(lo))[i])
                rhs.append(bound)
    return Polytope(np.array(rows), np.array(rhs))


inf = float("inf")
specs = [(Specification.safe_set(halfspaces([-0.5, -0.5, -inf, -inf], [0.5, 0.5, inf, inf])), (6.0, 6.0)),
         Specification.unsafe_set(halfspaces([1, 1, -inf, -inf], [2, 2, inf, inf]))]


def verify(net, split_depth):
    """The verdict of verify on the closed loop of the network and its time, as the benchmark sets it up."""
    sys = NeurNetContrSys(plant, net, 0.2)
    start = time.time()
    try:
        verdict = sys.verify(box([2.9, 2.9, 0, 0], [3.1, 3.1, 0, 0]), 6.0, 20, Rng(1), time_step=0.1, taylor_terms=1,
                         zonotope_order=10, tensor_order=2, error_order=0, intermediate_order=0,
                             poly_method="regression", specs=specs, split_depth=split_depth)
    except CORAError:  # the reach of a controller that is far from safe can break down
        verdict = "UNKNOWN"
    return verdict, time.time() - start


def mean_return(agent):
    """The mean return of the agent's actions without exploration from the initial set."""
    with torch.no_grad():
        obs = env.reset()
        total = torch.zeros(env.num_envs(), dtype=obs.dtype, device=obs.device)
        active = torch.ones(env.num_envs(), dtype=torch.bool, device=obs.device)
        while active.any():
            obs, rew, terminated, truncated = env.step(agent.act(obs))
            total += rew.to(total) * active
            active &= ~(terminated | truncated)
    return float(total.mean())


def on_default_backend(network):
    """The trained network with its weights as numpy arrays (verify runs on the default backend)."""
    def numpy(t):
        return torch.as_tensor(t).double().cpu().numpy()
    return NeuralNetwork([Linear(numpy(layer.W), numpy(layer.b)) if isinstance(layer, Layer) else layer
                          for layer in network.layers])


# Training and verification ------------------------------------------------------------------------

print(f"NAV, seed {args.seed}, {episodes} episodes, verify splits to depth {depth}\n")
print(f"{'controller':<22} {'return':>10} {'verdict':>10} {'train time':>10} {'verify time':>12}")
for name, agent in agents.items():
    history = agent.train(env, episodes=episodes)
    verdict, seconds = verify(on_default_backend(agent.actor_network), depth)
    print(f"{name:<22} {mean_return(agent):10.2f} {verdict:>10} {history['train_time']:8.1f} s {seconds:10.1f} s")

# the network of Wendl et al. that is shipped with the benchmark, as the reference
data = pathlib.Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "networks"
meta = json.loads((data / "nav_set.nn.json").read_text())
numbers = np.fromfile(data / "nav_set.nn.bin", dtype=np.float64)
activation = {"relu": [ReLU()], "tanh": [Tanh()], "identity": []}
shipped = []
for l in meta["layers"]:
    W = numbers[l["W"]:l["W"] + l["out"] * l["in"]].reshape(l["out"], l["in"])
    shipped += [Linear(W, numbers[l["b"]:l["b"] + l["out"]])] + activation[l["activation"]]
verdict, seconds = verify(NeuralNetwork(shipped), 9)
print(f"{'shipped (set-trained)':<22} {'-':>10} {verdict:>10} {'-':>10} {seconds:10.1f} s")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
