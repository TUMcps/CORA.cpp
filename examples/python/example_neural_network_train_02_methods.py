"""example_neural_network_train_02_methods - the six training methods of CORA on one problem

Point-based training, set-based training (Koller, Ladner, Althoff), PGD adversarial training (madry),
interval bound propagation (gowal), TRADES and SABR train the same network on the points of a circle.
Each method is a loss with options of its own; `NeuralNetwork.train` puts the loss, torch's Adam and a
data loader together. The robust methods raise the share of training points whose noise ball the
zonotope propagation certifies. The argument names the device ("cuda", "cuda:1" or "cpu"; default CUDA if there is
one), where the network and the data are moved before training.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_train_02_methods.py [device]

Outputs:
          accuracy and certified share of the balls of radius 0.03 around the points, per method

See also: example_neural_network_train_01_set_based, docs/nn_training.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   30-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import sys
import time

import torch
from cora.nn import NeuralNetwork, OptimizerOptions, ReLU
from cora.sets import Zonotope


dtype = torch.float64


def problem(n):
    """n points of [0, 1]^2 labeled by a circle, with one-hot targets (n, 2)."""
    x = torch.rand(n, 2, dtype=dtype)
    label = ((x - 0.5) ** 2).sum(1) < 0.1
    return x, torch.nn.functional.one_hot(label.long(), 2).to(dtype)


def new_network():
    """A network 2-16-16-2 of ReLUs with seeded random weights."""
    sizes = [2, 16, 16, 2]
    layers = [(torch.randn(o, i, dtype=dtype) / i ** 0.5, 0.1 * torch.randn(o, dtype=dtype))
              for i, o in zip(sizes, sizes[1:])]
    return NeuralNetwork([layers[0], ReLU(), layers[1], ReLU(), layers[2]])


def accuracy(net, x, t):
    return (net.evaluate(x).argmax(1) == t.argmax(1)).double().mean().item()


def certified(net, x, t, eps):
    """The share of the points whose eps-ball the zonotope propagation certifies as its class."""
    Y = net.evaluate(Zonotope(x, eps * torch.eye(2, dtype=dtype, device=x.device).expand(len(x), 2, 2)))
    return (Y.support_function(t.flip(1) - t) < 0).double().mean().item()


# Data -------------------------------------------------------------------------------------------

torch.manual_seed(1)
# the device: the argument, else CUDA if there is one
device = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
if device.startswith("cuda") and not torch.cuda.is_available():
    print("no GPU: running on the CPU")
    device = "cpu"
# drawn on the CPU (the same values on every device), then moved to the device
x, t = (a.to(device) for a in problem(300))
vx, vt = (a.to(device) for a in problem(200))


# Training -----------------------------------------------------------------------------------------

net = new_network().to("float64", device)

# the options of each method: the noise ball of radius 0.03, cut to [0, 1]^2
common = dict(loss="softmax+log", noise=0.03)
methods = {
    "point": dict(loss="softmax+log"),
    "set": dict(common, tau=0.02),
    "madry": dict(common, pgd_iterations=3),
    "gowal": dict(common),
    "trades": dict(common, pgd_iterations=3, lambda_=1.0),
    "sabr": dict(common, pgd_iterations=3, lambda_=0.5),
}
print("method    accuracy   certified   time")
for method, options in methods.items():
    start = time.time()
    trained, _ = net.train(x, t, vx, vt, method=method, optim=OptimizerOptions.adam(0.01),
                           max_epoch=40, mini_batch_size=50, **options)
    print(f"{method:<8} {accuracy(trained, vx, vt):9.3f} {certified(trained, vx, vt, 0.03):11.3f} {time.time() - start:6.1f}s")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
