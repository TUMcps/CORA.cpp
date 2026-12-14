"""_python_backend - backends written in Python: register_backend and ArrayApiBackend

A backend runs every algorithm of CORA.cpp on the arrays of another library. It is a Python class
that implements the core of `Tensor` (the names of BACKEND_CORE below, after the Python array API
standard) and is registered by name:

    @cora.register_backend("jax")
    class JaxBackend(cora.ArrayApiBackend):
        xp = jax.numpy                      # the library; most of the core follows from it

        def solve(self, A, b):              # write only what differs
            ...

    with cora.backend("jax"):
        Z = cora.sets.Zonotope(c, G)        # c, G: jax arrays; the results are jax arrays

The class is made into a backend when it is first used, with the device and options of the spec
("jax:gpu,fast"). docs/backend.md describes the core functions and how to test a backend.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       08-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import sys
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np

from ._cora import _register_backend, has_torch


T = TypeVar("T", bound=type)


# The functions that a backend class has to implement: construction and access, the operations of
# the core (CORA.cpp's Tensor::Impl) and the questions the converter asks of an array.
BACKEND_CORE = (
    "asarray",
    "to_host",
    "describe",
    "to_device",
    "to_dtype",
    "like",
    "full",
    "arange",
    "add",
    "subtract",
    "multiply",
    "divide",
    "pow",
    "maximum",
    "minimum",
    "remainder",
    "atan2",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "negative",
    "abs",
    "sign",
    "floor",
    "ceil",
    "round",
    "sqrt",
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "isnan",
    "isinf",
    "isfinite",
    "where",
    "sum",
    "prod",
    "max",
    "min",
    "argmax",
    "argmin",
    "cumsum",
    "reshape",
    "permute_dims",
    "broadcast_to",
    "slice",
    "take",
    "take_along_axis",
    "concat",
    "argsort",
    "matmul",
    "solve",
    "cholesky",
    "qr",
    "svd",
    "eigh",
)


def register_backend(name: str, replace: bool = False) -> Callable[[T], T]:
    """A decorator that registers a class as the backend `name`.

    The class implements the functions of `cora.BACKEND_CORE`; derive from `cora.ArrayApiBackend`
    for a library that follows the Python array API standard. It has an `array_type` (or
    `xp.ndarray`) and may list its `devices` and `options`. Its first docstring line is its
    description in the list of backends. Registering names every function that is missing. A
    taken name is an error unless `replace=True` (for notebooks); the names of the built-in
    backends cannot be taken. Where the package has no compiled torch, a backend of torch's
    tensors may take the name "torch" (the package's own does, cora/_torch_backend.py).

        @cora.register_backend("jax")
        class JaxBackend(cora.ArrayApiBackend):
            xp = jax.numpy

        with cora.backend("jax"):
            Z = cora.sets.Zonotope(c, G)      # c, G: jax arrays
    """

    def register(cls: T) -> T:
        _check_class(name, cls)
        description = (inspect.getdoc(cls) or "").strip().split("\n")[0]
        _register_backend(
            name,
            cls,
            _array_type(cls),
            description,
            tuple(getattr(cls, "devices", ("cpu",))),
            tuple(getattr(cls, "options", ())),
            replace,
        )
        return cls

    return register


class ArrayApiBackend:
    """A backend for a library that follows the Python array API standard: set `xp` to it.

    Everything of the core is implemented with the functions of `xp`; override what a library does
    differently. `devices` and `options` list what a spec may name ("jax:gpu,fast"), `array_type`
    is the class of its arrays (default `xp.ndarray`), and `default_device` the device of arrays
    made from numbers. The operations that CORA.cpp defines more narrowly than the standard (round
    half away from zero, the signs of the factorizations) are done here.
    """

    xp: Any = None
    array_type: Any = None
    devices: tuple[str, ...] = ("cpu",)
    options: tuple[str, ...] = ()
    default_device: str

    def __init__(self, device: str = "", options: Sequence[str] = ()) -> None:
        wrong = [o for o in options if o not in self.options]
        if wrong:
            raise ValueError(f"unknown option {wrong[0]!r}; the options are {list(self.options)}")
        kind, _, index = device.partition(":")
        if device and (kind not in self.devices or (index and not index.isdigit())):
            raise ValueError(f"unknown device {device!r}; the devices are {list(self.devices)}")
        self.default_device = device or self.devices[0]

    # arrays and host numbers -------------------------------------------------------------------

    def asarray(self, values: Any, shape: Sequence[int], dtype: str, device: str) -> Any:
        """An array of the shape from the host numbers (a flat float64 numpy array)."""
        xp = self.xp
        array = xp.reshape(xp.asarray(values, dtype=getattr(xp, dtype)), tuple(shape))
        return self.to_device(array, device)

    def to_host(self, x: Any) -> Any:
        """The entries as a numpy float64 array, row-major."""
        return np.asarray(x, dtype=np.float64).reshape(-1)

    def describe(self, x: Any) -> tuple[tuple[int, ...], str, str]:
        """The shape, the dtype name ("float64", "float32", else the library's) and the device."""
        if x.dtype == self.xp.float64:
            dtype = "float64"
        elif x.dtype == self.xp.float32:
            dtype = "float32"
        else:
            dtype = str(x.dtype)
        return tuple(x.shape), dtype, self.device_of(x)

    def device_of(self, x: Any) -> str:
        """The device of an array as a name that `parse_device` reads ("cpu", "cuda:0")."""
        return "cpu"

    def to_device(self, x: Any, device: str) -> Any:
        """The array on the device; the default has one device."""
        return x

    def to_dtype(self, x: Any, dtype: str) -> Any:
        """The array as "float64" or "float32"."""
        return self.xp.astype(x, getattr(self.xp, dtype))

    def like(self, x: Any, values: Any, shape: Sequence[int]) -> Any:
        """An array of the host numbers, in the dtype and on the device of x."""
        xp = self.xp
        array = xp.reshape(xp.asarray(values, dtype=x.dtype), tuple(shape))
        return self.to_device(array, self.device_of(x))

    def full(self, x: Any, shape: Sequence[int], value: float) -> Any:
        """An array of one value, like x."""
        return self.to_device(self.xp.full(tuple(shape), value, dtype=x.dtype), self.device_of(x))

    def arange(self, x: Any, n: int) -> Any:
        """0, 1, ..., n - 1, like x."""
        return self.to_device(self.xp.arange(n, dtype=x.dtype), self.device_of(x))

    # elementwise -------------------------------------------------------------------------------

    def add(self, a: Any, b: Any) -> Any:
        return self.xp.add(a, b)

    def subtract(self, a: Any, b: Any) -> Any:
        return self.xp.subtract(a, b)

    def multiply(self, a: Any, b: Any) -> Any:
        return self.xp.multiply(a, b)

    def divide(self, a: Any, b: Any) -> Any:
        return self.xp.divide(a, b)

    def pow(self, a: Any, b: Any) -> Any:
        return self.xp.pow(a, b)

    def maximum(self, a: Any, b: Any) -> Any:
        return self.xp.maximum(a, b)

    def minimum(self, a: Any, b: Any) -> Any:
        return self.xp.minimum(a, b)

    def remainder(self, a: Any, b: Any) -> Any:
        return self.xp.remainder(a, b)

    def atan2(self, a: Any, b: Any) -> Any:
        return self.xp.atan2(a, b)

    def equal(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.equal(a, b), a)

    def not_equal(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.not_equal(a, b), a)

    def less(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.less(a, b), a)

    def less_equal(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.less_equal(a, b), a)

    def greater(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.greater(a, b), a)

    def greater_equal(self, a: Any, b: Any) -> Any:
        return self._mask(self.xp.greater_equal(a, b), a)

    def negative(self, x: Any) -> Any:
        return self.xp.negative(x)

    def abs(self, x: Any) -> Any:
        return self.xp.abs(x)

    def sign(self, x: Any) -> Any:
        return self.xp.sign(x) + 0.0  # +0 for a zero of either sign, as CORA does

    def floor(self, x: Any) -> Any:
        return self.xp.floor(x)

    def ceil(self, x: Any) -> Any:
        return self.xp.ceil(x)

    def sqrt(self, x: Any) -> Any:
        return self.xp.sqrt(x)

    def exp(self, x: Any) -> Any:
        return self.xp.exp(x)

    def log(self, x: Any) -> Any:
        return self.xp.log(x)

    def sin(self, x: Any) -> Any:
        return self.xp.sin(x)

    def cos(self, x: Any) -> Any:
        return self.xp.cos(x)

    def tan(self, x: Any) -> Any:
        return self.xp.tan(x)

    def asin(self, x: Any) -> Any:
        return self.xp.asin(x)

    def acos(self, x: Any) -> Any:
        return self.xp.acos(x)

    def atan(self, x: Any) -> Any:
        return self.xp.atan(x)

    def sinh(self, x: Any) -> Any:
        return self.xp.sinh(x)

    def cosh(self, x: Any) -> Any:
        return self.xp.cosh(x)

    def tanh(self, x: Any) -> Any:
        return self.xp.tanh(x)

    def asinh(self, x: Any) -> Any:
        return self.xp.asinh(x)

    def acosh(self, x: Any) -> Any:
        return self.xp.acosh(x)

    def atanh(self, x: Any) -> Any:
        return self.xp.atanh(x)

    def isnan(self, x: Any) -> Any:
        return self._mask(self.xp.isnan(x), x)

    def isinf(self, x: Any) -> Any:
        return self._mask(self.xp.isinf(x), x)

    def isfinite(self, x: Any) -> Any:
        return self._mask(self.xp.isfinite(x), x)

    def round(self, x: Any) -> Any:
        """The nearest integer, halves away from zero (the standard rounds halves to even)."""
        xp = self.xp
        whole = xp.trunc(x)
        rest = x - whole
        return whole + xp.sign(rest) * self._mask(xp.abs(rest) >= 0.5, x) + 0.0

    def where(self, cond: Any, a: Any, b: Any) -> Any:
        """a where the condition is nonzero, else b."""
        return self.xp.where(cond != 0, a, b)

    # reductions --------------------------------------------------------------------------------

    def sum(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self.xp.sum(x, axis=axis, keepdims=keepdims)

    def prod(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self.xp.prod(x, axis=axis, keepdims=keepdims)

    def max(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self.xp.max(x, axis=axis, keepdims=keepdims)

    def min(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self.xp.min(x, axis=axis, keepdims=keepdims)

    def argmax(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self._mask(self.xp.argmax(x, axis=axis, keepdims=keepdims), x)

    def argmin(self, x: Any, axis: int, keepdims: bool) -> Any:
        return self._mask(self.xp.argmin(x, axis=axis, keepdims=keepdims), x)

    def cumsum(self, x: Any, axis: int) -> Any:
        """The running sum along an axis."""
        xp = self.xp
        return (xp.cumulative_sum if hasattr(xp, "cumulative_sum") else xp.cumsum)(x, axis=axis)

    # shape and selection -----------------------------------------------------------------------

    def reshape(self, x: Any, shape: Sequence[int]) -> Any:
        return self.xp.reshape(x, tuple(shape))

    def permute_dims(self, x: Any, axes: Sequence[int]) -> Any:
        return self.xp.permute_dims(x, tuple(axes))

    def broadcast_to(self, x: Any, shape: Sequence[int]) -> Any:
        return self.xp.broadcast_to(x, tuple(shape))

    def slice(self, x: Any, axis: int, start: int, stop: int, step: int) -> Any:
        """x[..., start:stop:step, ...] along one axis."""
        return x[(slice(None),) * axis + (slice(start, stop, step),)]

    def take(self, x: Any, idx: Any, axis: int) -> Any:
        """The entries at the indices (float entries holding integers) along an axis."""
        return self.xp.take(x, self._indices(idx), axis=axis)

    def take_along_axis(self, x: Any, idx: Any, axis: int) -> Any:
        """Per position, the entry at the index of the same position."""
        return self.xp.take_along_axis(x, self._indices(idx), axis=axis)

    def concat(self, parts: Sequence[Any], axis: int) -> Any:
        return self.xp.concat(list(parts), axis=axis)

    def argsort(self, x: Any, axis: int, descending: bool) -> Any:
        """The indices that sort along an axis, stable, as float entries."""
        return self._mask(self.xp.argsort(x, axis=axis, descending=descending, stable=True), x)

    # linear algebra ----------------------------------------------------------------------------

    def matmul(self, a: Any, b: Any) -> Any:
        return self.xp.matmul(a, b)

    def solve(self, A: Any, b: Any) -> Any:
        """x with A x = b, over the broadcast batch of both."""
        xp = self.xp
        batch = xp.broadcast_shapes(tuple(A.shape[:-2]), tuple(b.shape[:-2]))
        return xp.linalg.solve(
            xp.broadcast_to(A, batch + tuple(A.shape[-2:])),
            xp.broadcast_to(b, batch + tuple(b.shape[-2:])),
        )

    def cholesky(self, A: Any) -> Any:
        return self.xp.linalg.cholesky(A)

    def qr(self, A: Any) -> tuple[Any, Any]:
        """The reduced Q and R."""
        q, r = self.xp.linalg.qr(A, mode="reduced")
        return q, r

    def svd(self, A: Any) -> tuple[Any, Any, Any]:
        """The reduced U, the singular values as a column, and V (not its transpose)."""
        xp = self.xp
        u, s, vh = xp.linalg.svd(A, full_matrices=False)
        return u, xp.expand_dims(s, axis=-1), xp.matrix_transpose(vh)

    def eigh(self, A: Any) -> tuple[Any, Any]:
        """The eigenvalues (ascending, a column) and eigenvectors of a symmetric matrix."""
        w, v = self.xp.linalg.eigh(A)
        return self.xp.expand_dims(w, axis=-1), v

    # helpers -----------------------------------------------------------------------------------

    def _mask(self, x: Any, like: Any) -> Any:
        """x (a bool or integer array) in the dtype of like."""
        return self.xp.astype(x, like.dtype)

    def _indices(self, idx: Any) -> Any:
        """Integer indices from float entries."""
        return self.xp.astype(idx, self.xp.int64)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _check_class(name: str, cls: Any) -> None:
    """Raises WrongValue for a bad name or class, and NotSupported naming every
    core function that the class lacks."""
    from .errors import BY_NAME

    if not isinstance(name, str) or not name:
        raise BY_NAME["wrong_value"](f"cora.register_backend: the name {name!r} is no string")
    if not inspect.isclass(cls):
        raise BY_NAME["wrong_value"]("cora.register_backend: decorates a class, not " + repr(cls))
    missing = [f for f in BACKEND_CORE if not callable(getattr(cls, f, None))]
    if missing:
        raise BY_NAME["not_supported"](
            f"cora.register_backend: {cls.__name__} lacks {len(missing)} core function"
            f"{'' if len(missing) == 1 else 's'}: {', '.join(missing)} (see docs/backend.md)"
        )
    array_type = _array_type(cls)
    if array_type is None:
        raise BY_NAME["wrong_value"](
            f"cora.register_backend: {cls.__name__} needs an array_type (the class of its arrays)"
        )
    # numpy's arrays are eigen's; torch's tensors are the compiled torch's where the package has it
    torch_tensor = getattr(sys.modules.get("torch"), "Tensor", None)
    taken = [
        t
        for t in (np.ndarray, torch_tensor if has_torch else None)
        if t is not None and issubclass(t, array_type)
    ]
    if taken:
        raise BY_NAME["wrong_value"](
            f"cora.register_backend: the array type of {cls.__name__} would also take "
            f"{taken[0].__module__}.{taken[0].__name__}, which the eigen and torch backends own"
        )
    # the name torch is torch's tensors'
    if name == "torch" and (torch_tensor is None or array_type is not torch_tensor):
        raise BY_NAME["wrong_value"](
            f"cora.register_backend: the name 'torch' is for torch's tensors; {cls.__name__} "
            "has another array_type"
        )


def _array_type(cls: Any) -> Any:
    """The class (or tuple of classes) of the arrays of a backend class, None if it names none."""
    return getattr(cls, "array_type", None) or getattr(getattr(cls, "xp", None), "ndarray", None)


# ----------------------------------------  END OF CODE  ----------------------------------------- #
