"""nn - neural networks: evaluation on sets, verification and training

`NeuralNetwork` evaluates and trains on points, intervals and zonotopes; `NnVerifyOptions`,
`VerifyResult`, `verify_strategies` and `vnncomp_options` run and describe its verification;
`OptimizerOptions`, `Loss` and `make_loss` train it. The modules of this package read the files of
VNN-COMP: `cora.nn.vnnlib` (properties), `cora.nn.onnx_network` (ONNX networks), `cora.nn.verify`
(an instance into the verifier), `cora.nn.counterexample`, ... Reinforcement learning stands in
`cora.nn.rl`. The training losses, `Loss`, `make_loss` and the custom batch evaluations need a build
with libtorch: this module imports without it, and reading one of these names says so.

    from cora.nn import NeuralNetwork, OptimizerOptions

    net = NeuralNetwork([(W1, b1), (W2, b2)])
    Y = net.evaluate(X)

See also: cora.nn.rl, cora.sets, docs/nn_verification.md, docs/nn_training.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import (
    NeuralNetwork,
    NnVerifyOptions,
    OptimizerOptions,
    VerifyResult,
    cora_vnncomp_options,
    verify_strategies,
    vnncomp_options,
)
from .._home import adopt, torch_only


__all__ = [
    "NeuralNetwork",
    "NnVerifyOptions",
    "OptimizerOptions",
    "VerifyResult",
    "cora_vnncomp_options",
    "rl",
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
