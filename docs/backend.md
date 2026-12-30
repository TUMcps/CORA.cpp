# Adding a backend

A backend lets sets, systems and networks run on another array library. It implements the core of
`Tensor` for that library, registers under a name, and every algorithm of CORA.cpp then runs on it
without a change: `BackendScope scope("mylib");` in C++, `with cora.backend("mylib"):` in Python.
This page covers the core functions, what they must agree with, the registration in C++, the tests,
a backend written in Python, and a custom build of PyTorch.
The rules of the tensor itself are in [tensor.md](tensor.md).

## What a backend is

Two classes, both in `include/cora/global/tensor/tensor.h`:

- **`Tensor::Impl`** is one tensor of the backend. It holds the shape, dtype and device that every
  tensor carries, the id of its backend, and the entries in the library's own storage. Its virtual
  functions are the operations. 26 of them are pure virtual: the core. All others have a default made of
  core operations, so a backend that implements the core runs everything.
- **`Tensor::Backend`** makes `Impl`s from host numbers (`make`) and may name its default device.
  Its `name()` and `id()` are set by the registry. One object serves a spec such as `"mylib:gpu,fast"`
  for the whole program.

`Tensor` checks that the operands of an operation share backend, device and dtype before it calls the
backend, so an `Impl` may cast its operand to its own type without a test. The check compares the
`uint8_t` ids and takes no lock; a registered backend costs the same as a built-in one.

## The core functions

The core is the list of `core` rows of `ops.def` (`tensor_ops()` returns it; [tensor.md](tensor.md) lists
what each computes), grouped by the virtual function that carries them:

| function | operations | what it must do |
|---|---|---|
| `data`, `to(Device)`, `to(DType)`, `like`, `full`, `arange` | construction and access | `data` returns the entries row-major as doubles; `like`, `full` and `arange` make a tensor of this one's backend, device and dtype |
| `binary`, `scalar` | `add`, `subtract`, `multiply`, `divide`, `pow`, `maximum`, `minimum`, `remainder`, `atan2`, the six comparisons | broadcast as numpy; a comparison returns 0 or 1 in the operand's dtype; `remainder` is MATLAB's `mod` |
| `unary` | `negative`, `abs`, `sign`, `floor`, `ceil`, `round`, `sqrt`, the exponential, logarithm, trigonometric and hyperbolic functions, `isnan`, `isinf`, `isfinite` | `round` takes halves away from zero, a zero result is +0 |
| `where` | `where` | the first operand where the condition is nonzero |
| `reduce`, `cumsum` | `sum`, `prod`, `max`, `min`, `argmax`, `argmin`, `cumsum` | `argmax` and `argmin` return the first index; `keepdims` keeps the axis |
| `reshape`, `permute_dims`, `broadcast_to`, `slice`, `take`, `take_along_axis`, `concat`, `argsort` | shape and selection | row-major semantics; `argsort` is stable |
| `matmul`, `solve`, `cholesky`, `qr`, `svd`, `eigh` | linear algebra, batched over the leading axes | `qr` has a nonnegative diagonal of R, `svd` returns S as a column in descending order, the signs of the factors are fixed |

Each operation is also tagged with a gradient (`differentiable`, `piecewise`, `not_differentiable`);
a backend without automatic differentiation ignores the tag, as eigen and lean do.

**The check of linear programs.** Sets solve linear programs with CORA++'s own solver. On the backend
`lean` every answer is also checked in exact rational arithmetic (`linprog`), and a bound, a
point, "apart" and "empty" are kept only where the check proves them, so that they are certified there.
For zonotopes, "apart" and `reduce_scale` are checked in directed rounding instead, under the same
setting; `contains` answers up to its tolerance on every backend.
On every other backend the check is off by default: the answers are the solver's, within its tolerance.
The setting is `"auto"` (that default), `"on"` or `"off"`: `with cora.linprog_check("on"):`
(`LinProgCheckScope` in C++), `cora.set_default_linprog_check`, or `CORACPP_LINPROG_CHECK`. `"auto"`
reads this thread's backend (`cora.backend`, `set_default_backend`), not the one of a set's tensors.
[linear_programs.md](linear_programs.md) lists where an answer is used without the check, and how to plug
in a solver of your own.

**What the core must agree with.** The lean backend is the reference: it computes in the order of
operations of the CORALean oracle, and every other backend agrees with it as the `agreement` column of
`ops.def` says: **exact** (the same bits), **ulp k** (within k units in the last place), **sum k**
(within k n u S for the sum of n terms) or **norm k** (for the factorizations, on well-conditioned
operands). A backend whose arithmetic is faster but not bit-equal to lean is fine, within these bounds;
the sets and algorithms are tested against the oracle on lean, and carry over to a backend up to them.

**Certificates come with lean only.** A proven operation is tested bit for bit against CORALean's
proven algorithm on the backend `lean` (float64, round to nearest), so the certificate holds there, up
to rounding errors. `eigen`, `torch` and registered backends run the same algorithm, but agree with
lean only within a tolerance, and their solvers are trusted within their own tolerance. For a certified
result, use the lean backend.

**Rules that hold for all of them.**

- A tensor is immutable to the user. An operation returns a new `Impl`, or the same one when nothing
  changes (`self()`); it never writes into an operand. The in-place hooks (`binary_inplace`,
  `scalar_inplace`, `unary_inplace`) are optional: `Tensor` calls them only for a sole owner, and a
  backend that does not override them loses nothing but a copy.
- A result is on the device and in the dtype of its operands, with the id of the backend.
- A device other than the CPU is kept: an `Impl` reports the `Device` that its entries live on, and
  `to(Device)` moves them or raises `Error::wrong_value` for a device the backend does not have.
- Errors are `cora::Error` (`CORA_FAIL(Error::wrong_value, ...)`), not library exceptions.

**Faster versions of derived operations** are optional: `expm`, `sort`, `topk`, `kron`, `diag`, the norms,
the convolutions and the fused zonotope primitives are virtual with a default. An override must agree
with the default (`test_tensor_overrides`), and nothing else needs to change.

## Registering

```cpp
#include "cora/global/tensor/backend_registry.h"

struct MyBackend : cora::Tensor::Backend {
    explicit MyBackend(const cora::BackendSpec &spec);   // "mylib:gpu,fast": device "gpu", options {"fast"}
    cora::Tensor::Ptr make(const std::vector<double> &data, const cora::Shape &shape,
                           const std::string &device, cora::DType dtype) const override;
};

cora::register_backend<MyBackend>("mylib", {"my array library", {"cpu", "gpu"}, {"fast"}});

cora::BackendScope scope("mylib:gpu");             // new tensors from numbers are mylib tensors
```

The constructor from a `BackendSpec` is optional: a backend with a default constructor takes neither
device nor options, and a spec that has one is `Error::wrong_value`. The description, devices and
options for `backends()` are optional too. In `make`, the tensors carry `id()`
(`std::make_shared<MyTensor>(..., id())`); the registry sets `id()` and `name()` after it has made the
backend, so there is nothing to write for them.

A backend that needs more (shared state, a Python object) registers a factory instead, which makes
the backend of a spec and may raise for what it does not know:

```cpp
cora::register_backend("mylib", [state](const cora::BackendSpec &spec) {
    return std::make_shared<MyBackend>(state, spec);
});
```

- **The spec** is `name[:device][,option]...`. The registry cuts the name and hands the constructor
  or factory the rest, split into `device` and `options`. It parses and checks them, and raises
  `Error::wrong_value` for what it does not know; the same spec returns the same backend object,
  made on the first request.
- **The id** is assigned by the registry. `id()` is the `backend` of every `Impl` the backend makes
  (`Impl::backend`), and the operand check compares it as one byte. The built-in backends are 0
  (eigen), 1 (lean) and 2 (torch); id 2 and the name `torch` stay reserved in a build without
  libtorch, so no other backend is taken for it. Only torch's tensors by another route fill them
  (`register_torch_backend`, see "torch without libtorch" below).
- **The name** is made of letters, digits, `_`, `-` and `.`, not starting with a digit. A taken name
  is an error, unless `replace` is `true`; the built-in names cannot be replaced.
- **Replacing** (for a notebook that redefines its backend) registers the name again under a new id.
  Tensors of the old backend keep their id and keep working, and `backend_name_of` calls their
  backend `"mylib (replaced)"`; an operation on an old and a new tensor is the error for two
  backends. Scopes and the process default that hold the old backend keep it; every spec asked for
  afterwards gets the new one.
- **Devices.** A device other than `"cpu"` and `"cuda"` is a device type that the backend makes by
  name: `cora::device_type("npu")` returns the same `Device::Type` for the same name, and
  `Tensor::to("npu:1")`, `Tensor::zeros(shape, "npu")` and `Device::name()` use it; an index is a
  number from 0 to 127. The backend parses the device of a spec or of `make` with `parse_device`. A
  function that switches on `Device::Type` treats a type it does not know as a device it cannot
  read: a tensor on it is never taken for host memory (`device_memory` reports no memory,
  `free_device_cache` does nothing).
- **Listing.** `backends()` returns name, description, devices, options, id and whether the backend
  is built in, in the order of the ids. `cora.choices(cora.backend)` (`cora::choices("backend")`) returns them as
  the table of the argument, and `cora.help(cora.backend)` prints it.
- **Threads and exit.** Registering and looking up are safe from any thread. The registry is never
  destroyed, so a backend (a Python one holds Python objects) is never destroyed after the
  interpreter or other static objects have gone. The factory runs without a lock (a backend that
  calls into another runtime may need its lock), so two threads that ask for one new spec at once
  may both run it; the first result is kept.
- **Static libraries.** The built-in backends are registered when the registry is first used, from
  library code that every program with a `Tensor` links, so the linker cannot drop them and the
  order of static initializers does not matter. A registration of your own, from a global object of
  a file that nothing else references, can be dropped from a static library; register from a
  function that the program calls, or compile the file into the executable.

## Testing a backend

The two tests that every backend must pass take backends by name:

- `test_tensor_equivalence` runs every operation of `ops.def` on the backend and compares it with lean,
  within the agreement of the table;
- `test_tensor_overrides` compares each native version of a derived operation with its default.

```bash
cmake -S . -B build -DCORACPP_TEST_BACKEND_SOURCES=my_backend.cpp    # registers "mylib" on start-up
cmake --build build --target test_tensor_equivalence test_tensor_overrides
build/tests/global/tensor/test_tensor_equivalence mylib
build/tests/global/tensor/test_tensor_overrides mylib
```

Without names, both run on the backends of the build. `my_backend.cpp` defines the backend and registers it
from a global object, which works because the file is compiled into the test program itself:

```cpp
static const uint8_t registered = cora::register_backend("mylib", ...);
```

`tests/global/tensor/toy_backend.h` is a complete small backend (every core function forwards to lean, a
device type of its own, options), and `test_tensor_backend_registry` is the test of the registry itself. A
backend that passes the two tests above agrees with lean on every operation, and so runs the algorithms.

## A backend written in Python

A class that implements the core with the arrays of a Python library is a backend as well. The
library only has to follow the Python array API standard; NumPy 2 and JAX on the CPU were tried. Derive
from `cora.ArrayApiBackend`, name the namespace, and register the class. The complete example is
`examples/python/example_linear_reach_10_jax.py`.

```python
@cora.register_backend("jax", replace=True)
class JaxBackend(cora.ArrayApiBackend):
    """JAX arrays on the CPU or the GPU, one operation at a time."""

    xp = jnp                    # the namespace the core is implemented with
    array_type = jax.Array      # the class of its arrays
    devices = ("cpu", "gpu")

    def device_of(self, x):
        device = next(iter(x.devices()))
        return "cpu" if device.platform == "cpu" else f"cuda:{device.id}"

    def to_device(self, x, device):
        kind, _, index = device.partition(":")
        return jax.device_put(x, jax.devices("cpu" if kind == "cpu" else "gpu")[int(index or 0)])

with cora.backend("jax"):
    R = cora.dynamics.LinearSys(jnp.array(A)).reach(cora.sets.Zonotope(jnp.array(c), jnp.array(G)), ...)
```

Inside the block, JAX arrays go in and JAX arrays come out; NumPy and torch arrays are untouched
(`cora.backend("eigen")` and `"torch"` take them as before). The first line of the class docstring
is its description in `cora::backends()`.

What registering checks, and what it raises:

- every function of `cora.BACKEND_CORE` must exist; `cora.errors.NotSupported` names each that is
  missing (`ArrayApiBackend` has all of them);
- the name is new (or `replace=True`, for notebooks); a built-in name is never replaced;
- the `array_type` is not a base class of `numpy.ndarray`, which the eigen backend owns, or of
  `torch.Tensor` where the compiled torch is built in; the name `torch` is for torch's tensors only. A NumPy-based backend (the test uses one) needs an `ndarray` subclass of its own.
  Two backends should not share an array type: the newest registration takes the array.

Every call from C++ into the class takes the GIL, also from threads of the library that have none.
A Python exception becomes a `cora.CORAError` whose message names the backend, the function and the
exception; `NotImplementedError` is `NotSupported`, `ValueError` and `TypeError` are `WrongValue`, and an
exception that is a CORA error keeps its identifier. Every result is checked: the shape that the
operation implies, the dtype that was asked for (float64 or float32) and the device of the operands.
A result that fails is `WrongValue` naming the function.

Limits of a backend written in Python:

- each operation is a Python call, so it suits large operands, not small ones;
- the library must give a value for every array (no tracing): `jit` and `grad` through whole CORA
  functions are not supported (see #490);
- JAX needs float64: `jax.config.update("jax_enable_x64", True)`; the backend of the example raises a
  `WrongValue` that says so.

Algorithms that start threads of their own (`NeurNetContrSys.verify` with `split_threads`) work in
the calling thread on such a backend, as `Backend::allows_threads` says: the calls into Python are
serialized by the GIL anyway, and a worker that waits for it while the caller holds it would never
return.

To test it, run the equivalence with lean over every operation of `ops.def` on the backend, as the C++
test does for backends of C++. The module that registers `mylib` is named on the command line:

```bash
PYTHONPATH=build python tests/python/test_python_backend.py my_module:mylib
```

## torch without libtorch

A package built without libtorch (the wheels of `pip install corapp`) registers such a backend on the
torch of the environment itself, `cora/_torch_backend.py`: `TorchBackend` derives from
`ArrayApiBackend` with `array_api_compat.torch` as `xp`, reads the entries with `detach`, and calls
torch directly for the frequent operations. It takes the name `torch` and its reserved id 2
(`register_torch_backend` in C++), so `cora.backend("torch")`, `set_default_backend("torch")` and torch
tensors as arguments work as with the compiled backend, on any torch version, on the CPU and CUDA, with
gradients. Where the package has the compiled torch (`cora.has_torch`), torch tensors are the compiled
backend's, it is not registered, and no backend written in Python may take `torch.Tensor`.
`tests/python/test_torch_python_backend.py` runs the equivalence above on it and checks its gradients
against numbers of the compiled backend. Training and reinforcement learning need the compiled one.

## A custom build of PyTorch

This is the existing torch backend built against another PyTorch, not a new backend. Build CORA.cpp
against that build:

```bash
cmake -S . -B build -DCORACPP_TORCH=ON -DPython3_EXECUTABLE=/path/to/that/python
# or: -DCORACPP_TORCH=ON -DCORACPP_TORCH_DIR=/path/to/torch/package
```

The torch backend then wraps tensors of that build, and its own operators and kernels are used wherever
CORA.cpp calls libtorch, on the CPU and on CUDA, if the C++ API of that build is compatible with the
libtorch that CORA.cpp was written against (2.14). A tensor on another device type of libtorch is kept
with that device (`"meta"`, `"mps"`, `"xpu"`: `Tensor::device()` names it); the torch backend does not
take it for the CPU.

Not tried: a PyTorch built from source with changed kernels, an out-of-tree device type
(`privateuse1`), and a build with another C++ ABI than the one that CMake asks of the Python found. The
tests of the torch backend (`ctest -L gradcheck`, the `_torch` tests) are the way to find out.

## Limits

- Every operation goes through a virtual call, and a backend whose operations are slow to start (a
  library with a launch cost per call) is slow for small tensors. The algorithms are written on tensors
  of the leading batch axes, so they are fast on a batch.
- A backend whose operations must not run in several threads of the library at once overrides
  `Backend::allows_threads()` (default: true). Algorithms that start threads of their own (the pieces
  of `NeurNetContrSys::verify`) then work in the calling thread.
- Training and reinforcement learning (`src/nn/train`, `src/nn/rl`) are written on libtorch and need the
  torch backend; they check that themselves and raise an error on another backend.
- `Tensor::data()` reads the entries to the host; a backend that has no values to give (a tracing
  library) cannot run an algorithm that reads values.
