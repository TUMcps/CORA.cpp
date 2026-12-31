"""cora - CORA.cpp: set-based computing on Eigen (numpy), or on torch if installed.

The package is split into modules; every name has one home, and `import cora` imports them all:

    cora.sets            the sets and the functions on sets (Zonotope, Interval, plus, contains)
    cora.dynamics        the systems, hybrid automata, reachable sets, trajectories, conformance
    cora.nn              neural networks, their verification and training
    cora.nn.rl           reinforcement learning (agents, environments, replay buffer)
    cora.tensor          Tensor and the elementary functions (sin, exp, sqrt, ...), Expr
    cora.specification   Specification and signal temporal logic
    cora.plotting        plot, plot_over_time, Figure, subplots, save_tikz, the colors

This module holds the settings (backend, tolerance, checks, strict_gradients, set_num_threads,
has_torch, ...), `Rng`, the errors (cora.errors, CORAError, CORAWarning) and `Tensor`, which is also
`cora.tensor.Tensor`. Sets are immutable values, stored batch first as PyTorch's tensors: Z.center
(..., n), Z.generators (..., m, n) one per row, Z.dim; operators +, -, &, |, in, M @ Z and Z @ M
(linear maps) and s * Z (a number only). Settings are scoped: `with cora.backend("torch"):`, `with
cora.checks(False):`, `with cora.strict_gradients():`, `with cora.tolerance(1e-10):` (the `tol` of
every call that is given none; default: `cora.default_tol(dtype)`). cora.tensor.tensor_ops() lists
the Tensor operations with their tags. cora.set_num_threads(n) sets the width of the thread pools
(default: the CPU quota, the affinity mask and the physical cores; env CORACPP_NUM_THREADS or
OMP_NUM_THREADS). Errors are cora.errors classes (cora.errors.DimensionMismatch, ...), warnings
one cora.CORAWarning subclass per kind (cora.errors.ApproximationWarning, ...); cora.set_verbose
and `with cora.verbose(False):` switch verbose output, cora.set_output("json") prints it for
programs. A Python subclass of cora.sets.ContSet, a pair registered with
cora.sets.register_binary and an algorithm registered with cora.dynamics.register_algorithm work
like the built-in ones.

Syntax:
          from cora import Tensor
          from cora.sets import Zonotope
          from cora.dynamics import LinearSys, NonlinearSys
          from cora.nn import NeuralNetwork, ReLU
          from cora.plotting import plot
          X0 = Zonotope(c, G)
          sys = LinearSys(A)
          sys = LinearSys(A, B, C)
          R = sys.reach(initial_set=X0, t_final=2.0, alg="standard", time_step=0.1)
          vdp = NonlinearSys(lambda x: [x[1], (1 - x[0]**2) * x[1] - x[0]], 2)
          net = NeuralNetwork([(W1, b1), ReLU(), (W2, b2)])
          Y = net.evaluate(X)
          plot(R)
          R.plot()

Inputs:
          c - center of the zonotope (..., n)
          G - generators of the zonotope (..., m, n), one per row
          A - system matrix (..., n, n): one system, or a batch
          B - input matrix of x' = A x + B u
          C - output matrix of y = C x
          X - input points of the network (..., n)
          W1 - weights of the first layer
          b1 - bias of the first layer
          W2 - weights of the second layer
          b2 - bias of the second layer

Outputs:
          X0 - a zonotope, or a batch of them
          sys - a linear system x' = A x + B u, y = C x, or a nonlinear one
          R - the reachable set of the system from X0
          net - the neural network of the two layers
          Y - the outputs of the network at X
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       01-October-2026
# Last update:   14-December-2026
#                13-December-2026
#                30-November-2026 (training, reinforcement learning)
#                30-November-2026 (conformance)
#                07-December-2026 (the submodules)
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

try:
    import torch  # noqa: F401  registers the tensor type that the compiled module returns
except ImportError:  # numpy and Eigen only
    pass

from . import _terminal, banner, errors
from ._choices import choices  # noqa: F401  cora.choices, as cora.help not in __all__
from ._cora import (
    LinProg,
    LinProgResult,
    MiLinProg,
    MiLinProgResult,
    ParameterTable,
    Progress,
    Rng,
    Table,
    _default_tol,
    backend,
    checks,
    checks_enabled,
    current_backend,
    current_device,
    current_linprog_check,
    current_tolerance,
    display_options,
    format_duration,
    has_torch,
    lean,
    linprog,
    linprog_check,
    linprog_checked,
    linprog_solver,
    milinprog,
    num_threads,
    output_format,
    print_code,
    reduction,
    reset_verbose,
    set_checks_enabled,
    set_default_backend,
    set_default_linprog_check,
    set_default_tolerance,
    set_display_options,
    set_linprog_solver,
    set_num_threads,
    set_table_design,
    strict_gradients,
    table_design,
    to_json,
    tolerance,
    version,
)
from ._dtypes import _dtype
from ._help import help, help_json, proofs  # noqa: A004, F401  not exported by `from cora import *`
from ._home import adopt
from ._progress import progress
from ._python_backend import BACKEND_CORE, ArrayApiBackend, register_backend
from ._register import register
from ._settings import settings
from ._terminal import set_output, set_verbose, verbose
from ._torch_backend import _register as _register_torch
from .errors import CORAError, CORAWarning
from .tensor import Tensor


def default_tol(dtype="float64"):
    """The tolerance of a dtype when no `tol`, `cora.tolerance` or `cora.set_default_tolerance` says
    otherwise: 100 machine epsilons of the dtype."""
    return _default_tol(_dtype(dtype))


# the version without the "v" (PEP 440), from the one source in CMakeLists.txt
__version__ = version()[1:]

# torch tensors through a backend written in Python where no torch is compiled in (the wheels)
_register_torch()


# the submodules, after the names above, which they and the examples read from here
from . import dynamics, mcp, nn, plotting, sets, specification, tensor  # isort: skip  # noqa: E402


# CORAWarnings and infos are shown in CORA's form
_terminal.install()

# An example prints its opening "CORA info (example):" block here and its closing one on exit.
banner.install(current_backend, version)

__all__ = [
    "BACKEND_CORE",
    "ArrayApiBackend",
    "CORAError",
    "CORAWarning",
    "ParameterTable",
    "Progress",
    "Rng",
    "Table",
    "Tensor",
    "backend",
    "checks",
    "checks_enabled",
    "current_backend",
    "current_device",
    "current_linprog_check",
    "current_tolerance",
    "default_tol",
    "display_options",
    "dynamics",
    "errors",
    "format_duration",
    "has_torch",
    "lean",
    "linprog",
    "linprog_check",
    "linprog_checked",
    "linprog_solver",
    "mcp",
    "nn",
    "num_threads",
    "print_code",
    "output_format",
    "plotting",
    "progress",
    "reduction",
    "register",
    "register_backend",
    "reset_verbose",
    "sets",
    "settings",
    "set_checks_enabled",
    "set_default_backend",
    "set_default_linprog_check",
    "set_default_tolerance",
    "set_display_options",
    "set_linprog_solver",
    "set_num_threads",
    "set_output",
    "set_table_design",
    "set_verbose",
    "specification",
    "strict_gradients",
    "table_design",
    "tensor",
    "to_json",
    "tolerance",
    "verbose",
    "version",
    "LinProg",
    "LinProgResult",
    "MiLinProg",
    "MiLinProgResult",
    "milinprog",
]

adopt(
    __name__,
    [name for name in __all__ if name not in ("Tensor", "lean", "CORAError", "CORAWarning")],
)
CORAError.__module__ = CORAWarning.__module__ = __name__
ArrayApiBackend.__module__ = register_backend.__module__ = __name__
progress.__module__ = set_output.__module__ = set_verbose.__module__ = verbose.__module__ = __name__
settings.__module__ = register.__module__ = __name__

# ----------------------------------------  END OF CODE  ----------------------------------------- #
