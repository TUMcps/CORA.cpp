"""example_neural_network_train_04_optimizers - the optimizer options of CORA: SGD, Adam, the learning rate's decay and the gradient clipping

CORA's nnSGDOptimizer and nnAdamOptimizer are torch's SGD and Adam with CORA's hyperparameters
(OptimizerOptions): the learning rate, the momentum or the moment decays, the weight decay lambda
(coupled L2) and amsgrad. `train` adds the learning rate's decay after the epochs of lr_decay_epoch and the
clipping of the gradients' norm. The argument names the device ("cuda", "cuda:1" or "cpu"; default CUDA if there
is one), where the network and the data are moved before training.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_train_04_optimizers.py [device]

Outputs:
          the final training loss of each configuration

See also: example_neural_network_train_02_methods, docs/nn_training.md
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


# Training -----------------------------------------------------------------------------------------

net = new_network().to("float64", device)

runs = {
    "Adam": dict(optim=OptimizerOptions.adam(0.01)),
    "Adam, weight decay, amsgrad": dict(optim=OptimizerOptions.adam(0.01, lambda_=1e-4, amsgrad=True)),
    "SGD with momentum": dict(optim=OptimizerOptions.sgd(0.1, 0.9)),
    "SGD, lr x 0.5 after epochs 10 and 20": dict(optim=OptimizerOptions.sgd(0.1, 0.9), lr_decay=0.5,
                                                lr_decay_epoch=[10, 20]),
    "SGD, gradients clipped to norm 0.5": dict(optim=OptimizerOptions.sgd(0.1, 0.9), grad_threshold=0.5),
}
for name, options in runs.items():
    _, loss = net.train(x, t, method="point", loss="softmax+log", max_epoch=30, mini_batch_size=50, **options)
    print(f"{name:<40} final loss {loss['train'][-1]:.4f}  ({options['optim']})")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
