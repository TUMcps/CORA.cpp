"""_python_backend - backends written in Python: register_backend and ArrayApiBackend

A backend runs every algorithm of CORA.cpp on the arrays of another library. It is a Python class
that implements the core of `Tensor` (the names of BACKEND_CORE below, after the Python array API
standard)
and is registered by name:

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

# Authors:       Claude Sonnet 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import sys

import numpy as np

from ._cora import _register_backend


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


def register_backend(name, replace=False):
    """A decorator that registers a class as the backend `name`.

    The class implements the functions of `cora.BACKEND_CORE` (derive from `cora.ArrayApiBackend`
    for a
    library that follows the Python array API standard), has an `array_type` (or `xp.ndarray`),
    and may list its `devices` and `options`; its first docstring line is its description in
    the list of backends. Registering names every function that is missing. A taken name is an
    error unless `replace=True` (for notebooks); the names of the built-in backends cannot be taken.

        @cora.register_backend("jax")
        class JaxBackend(cora.ArrayApiBackend):
            xp = jax.numpy

        with cora.backend("jax"):
            Z = cora.sets.Zonotope(c, G)      # c, G: jax arrays
    """

    def register(cls):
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

    xp = None
    array_type = None
    devices = ("cpu",)
    options = ()

    def __init__(self, device="", options=()):
        wrong = [o for o in options if o not in self.options]
        if wrong:
            raise ValueError(f"unknown option {wrong[0]!r}; the options are {list(self.options)}")
        if device and device not in self.devices:
            raise ValueError(f"unknown device {device!r}; the devices are {list(self.devices)}")
        self.default_device = device or self.devices[0]

    # arrays and host numbers -------------------------------------------------------------------

    def asarray(self, values, shape, dtype, device):
        """An array of the shape from the host numbers (a flat float64 numpy array)."""
        xp = self.xp
        array = xp.reshape(xp.asarray(values, dtype=getattr(xp, dtype)), tuple(shape))
        return self.to_device(array, device)

    def to_host(self, x):
        """The entries as a numpy float64 array, row-major."""
        return np.asarray(x, dtype=np.float64).reshape(-1)

    def describe(self, x):
        """The shape, the dtype name ("float64", "float32", else the library's) and the device."""
        if x.dtype == self.xp.float64:
            dtype = "float64"
        elif x.dtype == self.xp.float32:
            dtype = "float32"
        else:
            dtype = str(x.dtype)
        return tuple(x.shape), dtype, self.device_of(x)

    def device_of(self, x):
        """The device of an array as a name that `parse_device` reads ("cpu", "cuda:0")."""
        return "cpu"

    def to_device(self, x, device):
        """The array on the device; the default has one device."""
        return x

    def to_dtype(self, x, dtype):
        """The array as "float64" or "float32"."""
        return self.xp.astype(x, getattr(self.xp, dtype))

    def like(self, x, values, shape):
        """An array of the host numbers, in the dtype and on the device of x."""
        xp = self.xp
        array = xp.reshape(xp.asarray(values, dtype=x.dtype), tuple(shape))
        return self.to_device(array, self.device_of(x))

    def full(self, x, shape, value):
        """An array of one value, like x."""
        return self.to_device(self.xp.full(tuple(shape), value, dtype=x.dtype), self.device_of(x))

    def arange(self, x, n):
        """0, 1, ..., n - 1, like x."""
        return self.to_device(self.xp.arange(n, dtype=x.dtype), self.device_of(x))

    # elementwise -------------------------------------------------------------------------------

    def add(self, a, b):
        return self.xp.add(a, b)

    def subtract(self, a, b):
        return self.xp.subtract(a, b)

    def multiply(self, a, b):
        return self.xp.multiply(a, b)

    def divide(self, a, b):
        return self.xp.divide(a, b)

    def pow(self, a, b):
        return self.xp.pow(a, b)

    def maximum(self, a, b):
        return self.xp.maximum(a, b)

    def minimum(self, a, b):
        return self.xp.minimum(a, b)

    def remainder(self, a, b):
        return self.xp.remainder(a, b)

    def atan2(self, a, b):
        return self.xp.atan2(a, b)

    def equal(self, a, b):
        return self._mask(self.xp.equal(a, b), a)

    def not_equal(self, a, b):
        return self._mask(self.xp.not_equal(a, b), a)

    def less(self, a, b):
        return self._mask(self.xp.less(a, b), a)

    def less_equal(self, a, b):
        return self._mask(self.xp.less_equal(a, b), a)

    def greater(self, a, b):
        return self._mask(self.xp.greater(a, b), a)

    def greater_equal(self, a, b):
        return self._mask(self.xp.greater_equal(a, b), a)

    def negative(self, x):
        return self.xp.negative(x)

    def abs(self, x):
        return self.xp.abs(x)

    def sign(self, x):
        return self.xp.sign(x)

    def floor(self, x):
        return self.xp.floor(x)

    def ceil(self, x):
        return self.xp.ceil(x)

    def sqrt(self, x):
        return self.xp.sqrt(x)

    def exp(self, x):
        return self.xp.exp(x)

    def log(self, x):
        return self.xp.log(x)

    def sin(self, x):
        return self.xp.sin(x)

    def cos(self, x):
        return self.xp.cos(x)

    def tan(self, x):
        return self.xp.tan(x)

    def asin(self, x):
        return self.xp.asin(x)

    def acos(self, x):
        return self.xp.acos(x)

    def atan(self, x):
        return self.xp.atan(x)

    def sinh(self, x):
        return self.xp.sinh(x)

    def cosh(self, x):
        return self.xp.cosh(x)

    def tanh(self, x):
        return self.xp.tanh(x)

    def asinh(self, x):
        return self.xp.asinh(x)

    def acosh(self, x):
        return self.xp.acosh(x)

    def atanh(self, x):
        return self.xp.atanh(x)

    def isnan(self, x):
        return self._mask(self.xp.isnan(x), x)

    def isinf(self, x):
        return self._mask(self.xp.isinf(x), x)

    def isfinite(self, x):
        return self._mask(self.xp.isfinite(x), x)

    def round(self, x):
        """The nearest integer, halves away from zero (the standard rounds halves to even)."""
        xp = self.xp
        whole = xp.trunc(x)
        rest = x - whole
        return whole + xp.sign(rest) * self._mask(xp.abs(rest) >= 0.5, x) + 0.0

    def where(self, cond, a, b):
        """a where the condition is nonzero, else b."""
        return self.xp.where(cond != 0, a, b)

    # reductions --------------------------------------------------------------------------------

    def sum(self, x, axis, keepdims):
        return self.xp.sum(x, axis=axis, keepdims=keepdims)

    def prod(self, x, axis, keepdims):
        return self.xp.prod(x, axis=axis, keepdims=keepdims)

    def max(self, x, axis, keepdims):
        return self.xp.max(x, axis=axis, keepdims=keepdims)

    def min(self, x, axis, keepdims):
        return self.xp.min(x, axis=axis, keepdims=keepdims)

    def argmax(self, x, axis, keepdims):
        return self._mask(self.xp.argmax(x, axis=axis, keepdims=keepdims), x)

    def argmin(self, x, axis, keepdims):
        return self._mask(self.xp.argmin(x, axis=axis, keepdims=keepdims), x)

    def cumsum(self, x, axis):
        """The running sum along an axis."""
        xp = self.xp
        return (xp.cumulative_sum if hasattr(xp, "cumulative_sum") else xp.cumsum)(x, axis=axis)

    # shape and selection -----------------------------------------------------------------------

    def reshape(self, x, shape):
        return self.xp.reshape(x, tuple(shape))

    def permute_dims(self, x, axes):
        return self.xp.permute_dims(x, tuple(axes))

    def broadcast_to(self, x, shape):
        return self.xp.broadcast_to(x, tuple(shape))

    def slice(self, x, axis, start, stop, step):
        """x[..., start:stop:step, ...] along one axis."""
        return x[(slice(None),) * axis + (slice(start, stop, step),)]

    def take(self, x, idx, axis):
        """The entries at the indices (float entries holding integers) along an axis."""
        return self.xp.take(x, self._indices(idx), axis=axis)

    def take_along_axis(self, x, idx, axis):
        """Per position, the entry at the index of the same position."""
        return self.xp.take_along_axis(x, self._indices(idx), axis=axis)

    def concat(self, parts, axis):
        return self.xp.concat(list(parts), axis=axis)

    def argsort(self, x, axis, descending):
        """The indices that sort along an axis, stable, as float entries."""
        return self._mask(self.xp.argsort(x, axis=axis, descending=descending, stable=True), x)

    # linear algebra ----------------------------------------------------------------------------

    def matmul(self, a, b):
        return self.xp.matmul(a, b)

    def solve(self, A, b):
        """x with A x = b, over the broadcast batch of both."""
        xp = self.xp
        batch = xp.broadcast_shapes(tuple(A.shape[:-2]), tuple(b.shape[:-2]))
        return xp.linalg.solve(
            xp.broadcast_to(A, batch + tuple(A.shape[-2:])),
            xp.broadcast_to(b, batch + tuple(b.shape[-2:])),
        )

    def cholesky(self, A):
        return self.xp.linalg.cholesky(A)

    def qr(self, A):
        """The reduced Q and R."""
        q, r = self.xp.linalg.qr(A, mode="reduced")
        return q, r

    def svd(self, A):
        """The reduced U, the singular values as a column, and V (not its transpose)."""
        xp = self.xp
        u, s, vh = xp.linalg.svd(A, full_matrices=False)
        return u, xp.expand_dims(s, axis=-1), xp.matrix_transpose(vh)

    def eigh(self, A):
        """The eigenvalues (ascending, a column) and eigenvectors of a symmetric matrix."""
        w, v = self.xp.linalg.eigh(A)
        return self.xp.expand_dims(w, axis=-1), v

    # helpers -----------------------------------------------------------------------------------

    def _mask(self, x, like):
        """x (a bool or integer array) in the dtype of like."""
        return self.xp.astype(x, like.dtype)

    def _indices(self, idx):
        """Integer indices from float entries."""
        return self.xp.astype(idx, self.xp.int64)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _check_class(name, cls):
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
    taken = [
        t
        for t in (np.ndarray, getattr(sys.modules.get("torch"), "Tensor", None))
        if t is not None and issubclass(t, array_type)
    ]
    if taken:
        raise BY_NAME["wrong_value"](
            f"cora.register_backend: the array type of {cls.__name__} would also take "
            f"{taken[0].__module__}.{taken[0].__name__}, which the eigen and torch backends own"
        )


def _array_type(cls):
    """The class (or tuple of classes) of the arrays of a backend class, None if it names none."""
    return getattr(cls, "array_type", None) or getattr(getattr(cls, "xp", None), "ndarray", None)


# ----------------------------------------  END OF CODE  ----------------------------------------- #
