"""tensor - backend-agnostic arrays: the Python side of the C++ `Tensor`.

    Tensor([[1, 2], [3, 4]])               # torch on the torch backend, numpy on eigen
    Tensor.zeros(3, 2, device="gpu")       # like Tensor::zeros(size, device)
    Tensor.eye(2), Tensor.ones(2, 3), Tensor.randn(3)
    Tensor.cos(0.2)                        # sin, cos, tan, exp, log, sqrt: no math or numpy

The constructors stand on the class only (there is no `eye` or `zeros` function). The elementary
functions are also plain functions of this module (`cora.tensor.sin`, ...); `sin`, `cos` and `exp`
also take the symbolic states (`cora.tensor.Expr`) of a NonlinearSys.
"""

# Authors:       Claude Sonnet 5.5
# Written:       01-October-2026
# Last update:   08-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from typing import TYPE_CHECKING

import numpy as np

from ._cora import Expr, _current_python_backend, current_backend, current_device, tensor_ops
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
from ._cora import sqrt as _sqrt_expr
from ._cora import tan as _tan_expr
from ._cora import tanh as _tanh_expr
from ._dtypes import _dtype
from ._home import adopt


if TYPE_CHECKING:
    from ._cora import Array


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
        if _current_python_backend() is None and (device not in (None, "cpu") or requires_grad):
            raise ValueError("cora.Tensor: the eigen backend is CPU-only and has no gradients")
        return _library(np.array(data, dtype=_dtype(dtype)), dtype, device)
    dtype = getattr(torch, _dtype(dtype))
    return torch.as_tensor(data, dtype=dtype, device=_device(device)).requires_grad_(requires_grad)


def _make(fill, shape, dtype, device):
    torch = _torch()
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    if torch is None:
        if _current_python_backend() is None and device not in (None, "cpu"):
            raise ValueError("cora: the eigen backend is CPU-only")
        return _library(getattr(np, fill)(shape, dtype=_dtype(dtype)), dtype, device)
    return getattr(torch, fill)(shape, dtype=getattr(torch, _dtype(dtype)), device=_device(device))


def _library(array, dtype, device=None):
    """A numpy array as an array of the current backend's library if that is written in Python."""
    backend = _current_python_backend()
    if backend is None:
        return array
    flat = np.ascontiguousarray(array, dtype=np.float64).reshape(-1)
    return backend.asarray(flat, array.shape, _dtype(dtype),
                           backend.default_device if device is None else device)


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

    function.__name__ = function.__qualname__ = name
    function.__doc__ = f"{name} of every element of a number or array" + (
        ", or of a symbolic expression." if expr is not None else ".")
    return function


def _torch():
    if current_backend() != "torch":
        return None
    import torch
    return torch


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

sqrt = _function("sqrt", _sqrt_expr)


class Tensor:
    """An array on the current backend, as C++ `Tensor`: `Tensor(data)` returns a torch tensor on
    the torch backend and a numpy array on eigen. The constructors and the elementwise functions
    are its static methods: `Tensor.eye(2)`, `Tensor.ones(2, 3)`, `Tensor.cos(0.2)`."""

    def __new__(cls, data, dtype="float64", device=None,  # type: ignore[misc]
                requires_grad=False) -> "Array":
        return _tensor(data, dtype, device, requires_grad)

    @staticmethod
    def zeros(*shape, dtype="float64", device=None):
        """Zeros of the given shape, e.g. Tensor.zeros(3, 2) or Tensor.zeros((3, 2))."""
        return _make("zeros", shape, dtype, device)

    @staticmethod
    def ones(*shape, dtype="float64", device=None):
        """Ones of the given shape."""
        return _make("ones", shape, dtype, device)

    @staticmethod
    def eye(n, dtype="float64", device=None):
        """The n-by-n identity."""
        torch = _torch()
        if torch is None:
            return _library(np.eye(n, dtype=_dtype(dtype)), dtype, device)
        return torch.eye(n, dtype=getattr(torch, _dtype(dtype)), device=_device(device))

    @staticmethod
    def randn(*shape, dtype="float64", device=None, seed=None):
        """Standard-normal entries; `seed` makes the draw repeatable."""
        torch = _torch()
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if torch is None:
            draw = np.random.default_rng(seed).standard_normal(shape).astype(_dtype(dtype))
            return _library(draw, dtype, device)
        g = None if seed is None else torch.Generator().manual_seed(seed)
        draw = torch.randn(shape, generator=g, dtype=torch.float64)
        return draw.to(dtype=getattr(torch, _dtype(dtype)), device=_device(device))

    sin = staticmethod(sin)
    cos = staticmethod(cos)
    tan = staticmethod(tan)
    exp = staticmethod(exp)
    log = staticmethod(log)
    sqrt = staticmethod(sqrt)

__all__ = [
    "Expr",
    "Tensor",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cos",
    "cosh",
    "exp",
    "log",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "tensor_ops",
]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
