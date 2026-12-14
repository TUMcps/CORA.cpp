"""example_neural_network_train_03_interval_bounds - interval bound propagation with autograd and with CORA's backward pass

Gowal et al.'s interval bound propagation trains the network on a mix of the loss of the outputs and the
loss of the worst-case logits over the interval bounds of the noise ball. The gradients come from autograd
through the interval propagation; with custom_backward=True they come from CORA's hand-written
backpropIntervalBatch (a custom autograd function that also gives the weights' gradients). Both give the
same network, and evaluate_interval_batch_custom is usable on its own.

Syntax:
          PYTHONPATH=build python examples/python/example_neural_network_train_03_interval_bounds.py

Outputs:
          the final losses and the largest weight difference of the two runs

See also: example_neural_network_train_02_methods, docs/nn_training.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import time

import torch
from cora.nn import NeuralNetwork, OptimizerOptions, ReLU, evaluate_interval_batch_custom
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
x, t = problem(300)


# Training -----------------------------------------------------------------------------------------

net = new_network()

runs = {}
for custom in (False, True):
    runs[custom] = net.train(x, t, method="gowal", loss="softmax+log", noise=0.03, custom_backward=custom,
                             optim=OptimizerOptions.adam(0.01), max_epoch=30, mini_batch_size=50)
    name = "CORA's backpropIntervalBatch" if custom else "autograd"
    print(f"{name:<28} final loss {runs[custom][1]['train'][-1]:.4f}, certified {certified(runs[custom][0], x, t, 0.03):.3f}")
gap = max((a - b).abs().max().item() for (a, _), (b, _) in
          zip(runs[False][0].layers, runs[True][0].layers))
print(f"the weights of the two runs differ by {gap:.2e}")

# the custom pass on its own: its gradients in the weights are autograd's
W = net.layers[0][0].clone().requires_grad_()
layers = [(W, net.layers[0][1])] + [tuple(layer) for layer in net.layers[1:]]
custom = NeuralNetwork([layers[0], ReLU(), layers[1], ReLU(), layers[2]])
lo, hi = evaluate_interval_batch_custom(custom, x - 0.03, x + 0.03)
(hi - lo).sum().backward()
print(f"d(width of the output intervals) / dW1 has the norm {W.grad.norm().item():.3f}")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
