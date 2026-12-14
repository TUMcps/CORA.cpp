"""example_neural_network_train_05_gpu - training on the GPU

The network, the data, the propagations, the random numbers and the optimizer stay on one device:
`device` names it ("cuda", "cuda:1" or "cpu"); by default the network's is used. `train` returns the trained
network on the device of the network it was given, so the example moves the network and the data to the device
first and the printed device is where training ran. Set-based training on CUDA is the same call as on the CPU.
Without a GPU the example runs on the CPU and says so.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_train_05_gpu.py [device]

Outputs:
          the device, the final loss and the time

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
    Y = net.evaluate(Zonotope(x, eps * torch.eye(2, dtype=dtype).expand(len(x), 2, 2)))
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


# Training -----------------------------------------------------------------------------------------

net = new_network().to("float64", device)

start = time.time()
trained, loss = net.train(x, t, method="set", loss="softmax+log", noise=0.03, tau=0.02, device=device,
                          optim=OptimizerOptions.adam(0.01), max_epoch=30, mini_batch_size=50)
print(f"device {device}: final loss {loss['train'][-1]:.4f} in {time.time() - start:.1f}s, "
      f"the network is on {trained.layers[0][0].device}")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
