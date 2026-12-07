"""example_linear_reach_04_backends - the same code on Eigen and on libtorch

The backend is chosen in a `with cora.backend(...)` block (or CORACPP_BACKEND from outside); cora.Tensor makes
numpy arrays on Eigen and torch tensors on libtorch, and everything built from them stays there.
Nothing else in the code changes, and the results come back as the array type of the backend.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_reach_04_backends.py

Outputs:
          the last center on each backend, and how much the two differ

See also: example_linear_reach_06_gpu
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from cora import backend, Tensor
from cora.dynamics import LinearSys
from cora.sets import Zonotope


def reach_oscillator():
    """The reachable set of a damped oscillator, on whichever backend is current."""


    # Parameters ----------------------------------------------------------------------------

    R0 = Zonotope(Tensor([1.0, 0.0]), 0.1 * Tensor.eye(2))


    # System Dynamics -----------------------------------------------------------------------

    sys = LinearSys(Tensor([[-0.1, 1.0], [-1.0, -0.1]]))


    # Reachability Analysis -----------------------------------------------------------------

    return sys.reach(R0, time_step=0.1, t_final=1.0, taylor_terms=8)


# Backends ----------------------------------------------------------------------------------

backends = ["eigen", "torch"]


# Reachability Analysis ---------------------------------------------------------------------

centers = {}

for spec in backends:
    with backend(spec):
        R = reach_oscillator()
    centers[spec] = R.time_interval[-1].center
    print(f"{spec}: the last center is {centers[spec]} ({type(centers[spec]).__module__})")


# Evaluation --------------------------------------------------------------------------------

gap = abs(centers["eigen"] - centers["torch"].numpy()).max()

print("eigen and torch differ by", float(gap))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
