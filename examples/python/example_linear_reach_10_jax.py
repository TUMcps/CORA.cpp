"""example_linear_reach_10_jax - reachability on JAX arrays, with a backend written in Python

A backend is a class that implements the core of Tensor with the arrays of one library. JAX
follows the Python array API standard, so ArrayApiBackend does most of it from the namespace
`xp = jax.numpy`; the class below only says which arrays are its own and where they live. Inside
`with backend("jax")` the sets take JAX arrays and return JAX arrays; the operations run one
by one (jit and grad through whole CORA functions are not supported). JAX computes in float32
unless float64 is switched on, which the backend requires. Prints a note and stops if JAX is not
installed.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_reach_10_jax.py

Outputs:
          the type of the result, and how far the last center is from the one on eigen

See also: example_linear_reach_04_backends, docs/backend.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np
from cora import ArrayApiBackend, backend, register_backend
from cora.dynamics import LinearSys
from cora.errors import WrongValue
from cora.sets import Zonotope


try:
    import jax
    import jax.numpy as jnp
except ImportError:
    print("JAX is not installed (pip install jax): nothing to show")
    raise SystemExit(0) from None

jax.config.update("jax_enable_x64", True)


# Backend -----------------------------------------------------------------------------------

PLATFORMS = ("cpu", "gpu")


@register_backend("jax", replace=True)
class JaxBackend(ArrayApiBackend):
    """JAX arrays on the CPU or the GPU, one operation at a time."""

    xp = jnp
    array_type = jax.Array
    devices = PLATFORMS

    def __init__(self, device="", options=()):
        if not jax.config.jax_enable_x64:
            raise WrongValue(
                "the jax backend needs float64: jax.config.update('jax_enable_x64', True) "
                "before the first array, or JAX_ENABLE_X64=1"
            )
        super().__init__(device, options)

    def device_of(self, x):
        device = next(iter(x.devices()))
        return "cpu" if device.platform == "cpu" else f"cuda:{device.id}"

    def to_device(self, x, device):
        kind, _, index = device.partition(":")
        return jax.device_put(x, jax.devices("cpu" if kind == "cpu" else "gpu")[int(index or 0)])


# Parameters --------------------------------------------------------------------------------

A = np.array([[-0.1, 1.0], [-1.0, -0.1]])

c, G = np.array([1.0, 0.0]), 0.1 * np.eye(2)


# Reachability Analysis ---------------------------------------------------------------------

with backend("jax"):
    R = LinearSys(jnp.array(A)).reach(Zonotope(jnp.array(c), jnp.array(G)), time_step=0.1, t_final=1.0, taylor_terms=8)
    last = R.time_interval[-1].center

with backend("eigen"):
    reference = LinearSys(A).reach(Zonotope(c, G), time_step=0.1, t_final=1.0, taylor_terms=8).time_interval[-1].center


# Evaluation --------------------------------------------------------------------------------

print(f"the last center is {last} ({type(last).__module__}.{type(last).__name__})")
print("it differs from the one on eigen by", float(np.max(np.abs(np.asarray(last) - reference))))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
