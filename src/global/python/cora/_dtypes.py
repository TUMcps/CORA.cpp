"""_dtypes - the names of the dtypes, shared by the package

`_dtype(dtype)` turns a name, a numpy dtype or a torch dtype into "float64" or "float32", for
`cora.default_tol` and the constructors of `cora.tensor.Tensor`.
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

_NAMES = {"float64": "float64", "double": "float64", "float32": "float32", "float": "float32"}


def _dtype(dtype):
    """The name of a dtype given as a name ("float64", "float32"), a numpy or a torch dtype."""
    name = str(getattr(dtype, "__name__", dtype)).replace("torch.", "")
    if name not in _NAMES:
        raise ValueError(f"cora: unknown dtype {dtype!r}; use 'float64' or 'float32'")
    return _NAMES[name]

# ----------------------------------------  END OF CODE  ----------------------------------------- #
