"""nn - neural networks: evaluation on sets, verification and training

`NeuralNetwork` evaluates and trains on points, intervals and zonotopes; it is built from a list of
layers, one class per layer (`Linear`, `Conv2d`, `BatchNorm`, ...) and per activation (`ReLU()`,
`Sigmoid()`, `Softmax()`, ...), with `Composite` for parallel paths; `NnVerifyOptions`,
`verify_strategies` and `vnncomp_options` run and describe its verification;
`OptimizerOptions`, `Loss` and `make_loss` train it. The modules of this package read the files of
VNN-COMP: `cora.nn.vnnlib` (properties), `cora.nn.onnx_network` (ONNX networks), `cora.nn.verify`
(an instance into the verifier; `verify_instance` takes the two files),
`cora.nn.counterexample`, ... Own strategies of the
verifier: `cora.nn.strategies`. Reinforcement learning stands in `cora.nn.rl`. The training losses,
`Loss`, `make_loss` and the custom batch evaluations need a build with libtorch: this module imports
without it, and reading one of these names says so.

    from cora.nn import NeuralNetwork, ReLU

    net = NeuralNetwork([(W1, b1), ReLU(), (W2, b2)])
    Y = net.evaluate(X)

See also: cora.nn.rl, cora.sets, docs/nn_verification.md, docs/nn_training.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import (
    AnyLayer,
    AvgPool2d,
    BatchNorm,
    Composite,
    Conv2d,
    ConvTranspose2d,
    Cos,
    Cube,
    ElementwiseAffine,
    Exp,
    Floor,
    Gather,
    GroupSort,
    Identity,
    Inverse,
    InvSqrtRoot,
    Layer,
    Linear,
    LipConstrLinear,
    MaxPool2d,
    NeuralNetwork,
    NnVerifyOptions,
    OptimizerOptions,
    Product,
    Reciprocal,
    ReLU,
    Root,
    Sigmoid,
    Sign,
    Sin,
    Softmax,
    Softplus,
    Square,
    Tanh,
    cora_vnncomp_options,
    verify_strategies,
    vnncomp_options,
)
from .._home import adopt, torch_only
from .instance import verify_instance
from .strategies import (
    register_attack,
    register_bounding,
    register_heuristic,
    register_input_split_heuristic,
)


__all__ = [
    "AnyLayer",
    "AvgPool2d",
    "BatchNorm",
    "Composite",
    "Conv2d",
    "ConvTranspose2d",
    "Cos",
    "Cube",
    "ElementwiseAffine",
    "Exp",
    "Floor",
    "Gather",
    "GroupSort",
    "Identity",
    "InvSqrtRoot",
    "Inverse",
    "Layer",
    "Linear",
    "LipConstrLinear",
    "MaxPool2d",
    "Product",
    "ReLU",
    "Reciprocal",
    "Root",
    "Sigmoid",
    "Sign",
    "Sin",
    "Softmax",
    "Softplus",
    "Square",
    "Tanh",
    "NeuralNetwork",
    "NnVerifyOptions",
    "OptimizerOptions",
    "cora_vnncomp_options",
    "register_attack",
    "register_bounding",
    "register_heuristic",
    "register_input_split_heuristic",
    "rl",
    "verify_instance",
    "verify_strategies",
    "vnncomp_options",
]

# the losses of training and the custom backward passes need libtorch
try:
    from .._cora import (
        Loss,
        evaluate_interval_batch_custom,
        evaluate_zonotope_batch_custom,
        make_loss,
    )

    __all__ += [
        "Loss",
        "evaluate_interval_batch_custom",
        "evaluate_zonotope_batch_custom",
        "make_loss",
    ]
except ImportError:  # a build without libtorch
    __getattr__ = torch_only(__name__, ["Loss", "evaluate_interval_batch_custom",
                                        "evaluate_zonotope_batch_custom", "make_loss"])

adopt(__name__)

from . import rl  # noqa: E402  reinforcement learning, after the names it reads from here

# ----------------------------------------  END OF CODE  ----------------------------------------- #
