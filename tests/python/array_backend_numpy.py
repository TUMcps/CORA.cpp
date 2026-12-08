"""array_backend_numpy - a backend written in Python on NumPy, for the tests of the Python backends

NumPy follows the Python array API standard, so cora.ArrayApiBackend implements the core with it.
To tell the arrays of this backend from the NumPy arrays of the eigen backend, they are a subclass,
`Arr`: every result of the namespace is viewed as one. The tests register it as "npy" and run it
against lean like any backend (test_python_backend.py).
"""

# Authors:       Claude Sonnet 5.5
# Written:       08-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import types

import cora
import numpy as np


class Arr(np.ndarray):
    """The arrays of the backend "npy": NumPy arrays that the eigen backend does not take."""


class Namespace:
    """NumPy as an array API namespace whose arrays are `Arr`."""

    ndarray = Arr

    def __init__(self, module=np):
        self._module = module

    def __getattr__(self, name):
        attribute = getattr(self._module, name)
        if isinstance(attribute, types.ModuleType):
            return Namespace(attribute)
        if callable(attribute) and not isinstance(attribute, type):
            return lambda *args, **kwargs: _as_arr(attribute(*args, **kwargs))
        return attribute


@cora.register_backend("npy", replace=True)
class NumpyBackend(cora.ArrayApiBackend):
    """NumPy arrays of the subclass Arr, through the array API namespace above."""

    xp = Namespace()
    array_type = Arr


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _as_arr(result):
    """The arrays in a result (an array, a scalar or a tuple of them) as Arr."""
    if isinstance(result, tuple):
        return tuple(_as_arr(r) for r in result)
    if isinstance(result, np.generic):
        result = np.asarray(result)
    if isinstance(result, np.ndarray) and not isinstance(result, Arr):
        return result.view(Arr)
    return result


# ----------------------------------------  END OF CODE  ----------------------------------------- #
