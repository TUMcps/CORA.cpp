"""_torch_backend - torch tensors through a backend written in Python, where no torch is compiled in

A package built without libtorch (the wheels of `pip install corapp`) still runs on torch tensors:
this class implements the core of Tensor with the torch of the environment, any version, on the
CPU or CUDA, and registers as "torch". `with cora.backend("torch"):`, `set_default_backend("torch")`
and torch tensors as arguments then work as with the compiled backend, gradients included. Every
operation is a Python call, so small tensors run slower than on the compiled backend (#546). Where
the package has the compiled torch (cora.has_torch), it takes torch tensors, and this backend is
not registered.

Syntax:
          _register()
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: the Python package has no CORA counterpart.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from typing import Any

from ._cora import has_torch
from ._python_backend import ArrayApiBackend, register_backend


try:
    import array_api_compat.torch as torch_xp
    import torch
except ImportError:  # no torch, or the package's dependency array-api-compat is missing
    torch = None


def _register() -> None:
    """Registers TorchBackend as "torch" if torch is installed and not compiled in."""
    if torch is None or has_torch:
        return
    register_backend("torch")(TorchBackend)


if torch is not None:

    class TorchBackend(ArrayApiBackend):
        """torch through Python: any torch version, CPU and CUDA; not certified (use lean)"""

        xp = torch_xp
        array_type = torch.Tensor
        devices = ("cpu", "cuda")

        # arrays and host numbers ---------------------------------------------------------------

        def to_host(self, x: Any) -> Any:
            """The entries as a numpy float64 array, row-major, detached from the graph."""
            return x.detach().to("cpu", torch.float64).numpy().reshape(-1)

        def device_of(self, x: Any) -> str:
            """The device as `parse_device` reads it: cpu, or the type with its index (cuda:0)."""
            device = x.device
            return "cpu" if device.type == "cpu" else f"{device.type}:{device.index or 0}"

        def to_device(self, x: Any, device: str) -> Any:
            """The tensor on the device; the same tensor if it is there."""
            return x.to(device)

        # the frequent operations straight on torch (the namespace's wrappers cost a call each) ----

        add = staticmethod(torch.add)
        subtract = staticmethod(torch.sub)
        multiply = staticmethod(torch.mul)
        divide = staticmethod(torch.div)
        maximum = staticmethod(torch.maximum)
        minimum = staticmethod(torch.minimum)
        negative = staticmethod(torch.neg)
        abs = staticmethod(torch.abs)
        sqrt = staticmethod(torch.sqrt)
        exp = staticmethod(torch.exp)
        matmul = staticmethod(torch.matmul)

        def reshape(self, x: Any, shape: Any) -> Any:
            return torch.reshape(x, tuple(shape))

        def permute_dims(self, x: Any, axes: Any) -> Any:
            return torch.permute(x, tuple(axes))

        def broadcast_to(self, x: Any, shape: Any) -> Any:
            return torch.broadcast_to(x, tuple(shape))

        def sum(self, x: Any, axis: int, keepdims: bool) -> Any:
            return torch.sum(x, dim=axis, keepdim=keepdims)

        def concat(self, parts: Any, axis: int) -> Any:
            return torch.cat(list(parts), dim=axis)

        def _mask(self, x: Any, like: Any) -> Any:
            """x (a bool or integer tensor) in the dtype of like."""
            return x.to(like.dtype)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
