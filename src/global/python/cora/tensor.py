"""tensor - backend-agnostic arrays: the Python side of the C++ `Tensor`.

    Tensor([[1, 2], [3, 4]])               # torch on the torch backend, numpy on eigen
    Tensor.zeros(3, 2, device="gpu")       # like Tensor::zeros(size, device)
    Tensor.eye(2), Tensor.ones(2, 3), Tensor.randn(3)
    Tensor.cos(0.2)                        # sin, cos, tan, exp, log, sqrt: no math or numpy

The constructors and the functions are also plain functions of the package (`cora.zeros`,
`cora.sin`, ...); `cora.sin`, `cos` and `exp` also take the symbolic states of a NonlinearSys.
"""

# Authors:       Claude Sonnet 5.5
# Written:       01-October-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from typing import TYPE_CHECKING

import numpy as np

from ._cora import Expr, _default_tol, current_backend, current_device
from ._cora import acos as _acos_expr
from ._cora import acosh as _acosh_expr
from ._cora import asin as _asin_expr
from ._cora import asinh as _asinh_expr
from ._cora import atan as _atan_expr
from ._cora import atanh as _atanh_expr
from ._cora import cos as _cos_expr
from ._cora import cosh as _cosh_expr
from ._cora import exp as _exp_expr
from ._cora import log as _log_expr
from ._cora import sin as _sin_expr
from ._cora import sinh as _sinh_expr
from ._cora import tan as _tan_expr
from ._cora import tanh as _tanh_expr


if TYPE_CHECKING:
    from ._cora import Array


def default_tol(dtype="float64"):
    """The tolerance of a dtype when no `tol`, `cora.tolerance` or `cora.set_default_tolerance`
    says otherwise: 100 machine epsilons of the dtype."""
    return _default_tol(_dtype(dtype))


def _device(device):
    """The device of a constructor: the one given ("gpu" is "cuda"), else the current backend's
    (cuda for torch:cuda, the CPU for torch), as C++ builds new tensors on the backend's device."""
    if device is None:
        return current_device()
    return "cuda" if device == "gpu" else device


def _tensor(data, dtype="float64", device=None, requires_grad=False):
    """Array of `data` on the current backend; `dtype` is "float64" or "float32", `device`
    ("cpu"/"gpu"/"cuda:N") and `requires_grad` apply to torch only."""
    torch = _torch()
    if torch is None:
        if device not in (None, "cpu") or requires_grad:
            raise ValueError("cora.Tensor: the eigen backend is CPU-only and has no gradients")
        return np.array(data, dtype=_dtype(dtype))
    dtype = getattr(torch, _dtype(dtype))
    return torch.as_tensor(data, dtype=dtype, device=_device(device)).requires_grad_(requires_grad)


def _make(fill, shape, dtype, device):
    torch = _torch()
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    if torch is None:
        if device not in (None, "cpu"):
            raise ValueError("cora: the eigen backend is CPU-only")
        return getattr(np, fill)(shape, dtype=_dtype(dtype))
    return getattr(torch, fill)(shape, dtype=getattr(torch, _dtype(dtype)), device=_device(device))


def zeros(*shape, dtype="float64", device=None):
    """Zeros of the given shape, e.g. zeros(3, 2) or zeros((3, 2))."""
    return _make("zeros", shape, dtype, device)


def ones(*shape, dtype="float64", device=None):
    """Ones of the given shape."""
    return _make("ones", shape, dtype, device)


def eye(n, dtype="float64", device=None):
    """The n-by-n identity."""
    torch = _torch()
    if torch is None:
        return np.eye(n, dtype=_dtype(dtype))
    return torch.eye(n, dtype=getattr(torch, _dtype(dtype)), device=_device(device))


def randn(*shape, dtype="float64", device=None, seed=None):
    """Standard-normal entries; `seed` makes the draw repeatable."""
    torch = _torch()
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    if torch is None:
        return np.random.default_rng(seed).standard_normal(shape).astype(_dtype(dtype))
    g = None if seed is None else torch.Generator().manual_seed(seed)
    draw = torch.randn(shape, generator=g, dtype=torch.float64)
    return draw.to(dtype=getattr(torch, _dtype(dtype)), device=_device(device))


_NUMPY_NAMES = {n: "arc" + n[1:] for n in ("asin", "acos", "atan", "asinh", "acosh", "atanh")}


def _unary(name, x):
    """The function `name` of numpy or torch applied to every element of x."""
    torch = _torch()
    if torch is None:
        return getattr(np, _NUMPY_NAMES.get(name, name))(np.asarray(x, dtype=np.float64))
    return getattr(torch, name)(torch.as_tensor(x, dtype=torch.float64))


def _function(name, expr):
    def function(x):
        if expr is not None and isinstance(x, Expr):
            return expr(x)
        return _unary(name, x)

    function.__name__ = name
    function.__doc__ = f"{name} of every element of a number or array" + (
        ", or of a symbolic expression." if expr is not None else ".")
    return function


def _torch():
    if not current_backend().startswith("torch"):
        return None
    import torch
    return torch


_NAMES = {"float64": "float64", "double": "float64", "float32": "float32", "float": "float32"}


def _dtype(dtype):
    """The name of a dtype given as a name ("float64", "float32"), a numpy or a torch dtype."""
    name = str(getattr(dtype, "__name__", dtype)).replace("torch.", "")
    if name not in _NAMES:
        raise ValueError(f"cora: unknown dtype {dtype!r}; use 'float64' or 'float32'")
    return _NAMES[name]


sin = _function("sin", _sin_expr)

cos = _function("cos", _cos_expr)

exp = _function("exp", _exp_expr)

tan = _function("tan", _tan_expr)

log = _function("log", _log_expr)

asin = _function("asin", _asin_expr)

acos = _function("acos", _acos_expr)

atan = _function("atan", _atan_expr)

sinh = _function("sinh", _sinh_expr)

cosh = _function("cosh", _cosh_expr)

tanh = _function("tanh", _tanh_expr)

asinh = _function("asinh", _asinh_expr)

acosh = _function("acosh", _acosh_expr)

atanh = _function("atanh", _atanh_expr)

sqrt = _function("sqrt", None)


class Tensor:
    """An array on the current backend, as C++ `Tensor`: `Tensor(data)` returns a torch tensor on
    the torch backend and a numpy array on eigen. The constructors and the elementwise functions
    are its static methods: `Tensor.eye(2)`, `Tensor.ones(2, 3)`, `Tensor.cos(0.2)`."""

    def __new__(cls, data, dtype="float64", device=None,  # type: ignore[misc]
                requires_grad=False) -> "Array":
        return _tensor(data, dtype, device, requires_grad)

    zeros = staticmethod(zeros)
    ones = staticmethod(ones)
    eye = staticmethod(eye)
    randn = staticmethod(randn)
    sin = staticmethod(sin)
    cos = staticmethod(cos)
    tan = staticmethod(tan)
    exp = staticmethod(exp)
    log = staticmethod(log)
    sqrt = staticmethod(sqrt)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
