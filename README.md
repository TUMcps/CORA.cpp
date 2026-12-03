# CORA.cpp

Parts of [CORA](https://cora.in.tum.de), the toolbox for set-based computing, in C++ and Python.
Runs on CPU and GPU, batches automatically, is differentiable. Names are those of MATLAB CORA in
C++ and Python style: `cont_set/zonotope/support_function.cpp` is `@zonotope/supportFunc.m`, and every
operation file names its CORA file ([docs/naming.md](docs/naming.md) has the table).

C++:

```cpp
#include "cora/cora.h"
using namespace cora;

Tensor A({{-0.1, 1}, {-1, -0.1}});                                     // x' = A x
Zonotope X0(Tensor({1, 0}), 0.1 * Tensor::eye(2));                     // center, generators
ReachSet R = LinearSys(A).reach({.initial_set = X0, .t_final = 5.0},   // the problem
                                alg::Standard{.time_step = 0.1});      // the algorithm
Specification spec = Specification::unsafe_set(                        // stay out of x1 <= -0.75
    Polytope(Tensor({{1, 0}}), Tensor({{-0.75}})));
bool safe = spec.check(R.time_interval);
plot(R, {0, 1});                                                       // dimensions to show
figure().save("reach.svg");                                            // C++ writes SVG
```

Python:

```python
from cora import Tensor, Zonotope, Polytope, LinearSys, Specification, eye, plot

A = Tensor([[-0.1, 1], [-1, -0.1]])                                    # x' = A x
X0 = Zonotope(Tensor([1, 0]), 0.1 * eye(2))                            # center, generators
R = LinearSys(A).reach(X0, t_final=5.0, alg="standard", time_step=0.1)
spec = Specification.unsafe_set(Polytope(Tensor([[1, 0]]), Tensor([-0.75])))  # stay out of x1 <= -0.75
safe = spec.check(R.time_interval)
plot(R)                                                                # dims default to (0, 1)
```

## Install

Needs a C++20 compiler and CMake 3.25 or newer, on Linux, macOS or Windows:

```bash
cmake --workflow --preset core        # or: see table below for python, torch, cuda
```

The same in separate steps:

```bash
cmake --preset core
cmake --build --preset core
ctest --preset core
```

| preset | installs |
| --- | --- |
| `core` | eigen |
| `torch` | eigen + torch |
| `torch-cuda` | eigen + torch + cuda |
| `python` | eigen + python + numpy |
| `python-torch` | eigen + python + numpy + torch |
| `python-torch-cuda` | eigen + python + numpy + torch + cuda |

- Eigen is downloaded if it is not installed.
- The Python presets create `.venv` in the project folder and install into it only
  (`scripts/requirements-python.txt`, or `scripts/requirements-python-torch.txt` for torch).
  They need Python 3.10 or newer; CMake stops with an error on an older one.
- Use the package with `.venv`'s Python and `PYTHONPATH=build/python` (Windows: `set PYTHONPATH=build\python`).
- Windows with MSVC (`msvc-cuda`): configure from a Developer Command Prompt for VS (or after `vcvars64.bat`);
  CMake stops otherwise. After a configure without it, delete `CMakeCache.txt` and `CMakeFiles` of the build folder.
- VS Code: `scripts/setup_local.sh` writes `.vscode/settings.json` on Linux and macOS; on Windows run
  `.venv\Scripts\python scripts\setup_vscode.py` once after the first build, or F5 finds no program to debug.
- The nightly CI builds `core`, `python` on Linux, macOS and Windows, and `torch`, `python-torch` on Linux only;
  the CUDA presets (CUDA 12.6) are not built there.
- **Without admin rights** (no CMake, no Python headers):
  - `python3 -m venv ~/tools && ~/tools/bin/pip install cmake ninja clang-format clang-tidy` gives the
    build tools; put `~/tools/bin` on `PATH`.
  - A system Python without its development files (no `python3-dev`) cannot build the Python package.
    A standalone Python ships them: `uv python install 3.11` (or conda), then configure with
    `-DPython3_EXECUTABLE=<that python>`. CMake otherwise takes the first Python on `PATH`.
- **GPU hosts:** `python-torch-cuda` builds against the libtorch inside the CUDA torch wheel; no CUDA toolkit
  (nvcc) is needed, only the NVIDIA driver. `torch-cuda` downloads libtorch (about 2.5 GB) from
  `download.pytorch.org/libtorch`; if that fails, use `python-torch-cuda`, or pip install a CUDA torch and
  configure with `-DCORACPP_TORCH=ON -DPython3_EXECUTABLE=<that python>`.
- Use the system compiler: a conda gcc 16 fails with `-Werror=stringop-overflow`.
- Linux and WSL2 also have `scripts/setup_local.sh` (a conda environment). In VS Code, open an example
  and press `F5`.

## Examples

One file per topic, in [`examples/cpp`](examples/cpp) and [`examples/python`](examples/python):
reachability of linear and nonlinear systems, specifications, backends, batching, GPU, gradients,
learning, conformal prediction, neural network verification, and the CORALean oracle.

MATLAB: [`examples/matlab`](examples/matlab) computes in CORA.cpp and plots with CORA (`toPy`/`fromPy`,
CORA branch `feature/coracpp-python`); it uses the `python` preset and the same Python as MATLAB.

Benchmarks: [`examples/benchmarks`](examples/benchmarks) runs the ARCH-COMP AFF instances of MATLAB CORA in C++ and Python on the same data.

Differences from MATLAB: points are columns `(n, 1)` in C++ (1-D in Python); `R.time_interval[k]`
covers `[k*time_step, (k+1)*time_step]` and `R.time_point[k]` is at `k*time_step` (0-based). Errors
carry CORA's identifiers (`cora::Error`, `cora.errors.WrongValue` for `CORA:wrongValue`); the input
checks can be switched off (`ChecksScope`, `with cora.checks(False):`, CMake `CORACPP_CHECKS=OFF`).

Use it from another CMake project after `cmake --install build --prefix <dir>`:
`find_package(CORA)` and `target_link_libraries(app PRIVATE CORA::cora)`. The design is in
[docs/architecture.md](docs/architecture.md).

## Coverage

How much of CORA this has, and how much of it is checked against CORALean, per CORA method
([the tables](coverage/README.md), generated from the tree and enforced by `ctest`).

`python scripts/coverage/coverage.py --summary` prints the totals per group and class; every CI run shows
them in its job summary.

Files are also reviewed by people: `python scripts/review.py --status` shows how many
([CONTRIBUTING.md](CONTRIBUTING.md), "Reviews").

## Connection to CORALean

![CORA.cpp and CORALean](docs/coralean.svg)

With the oracle set up (`CORACPP_ORACLE`, see [CONTRIBUTING.md](CONTRIBUTING.md)), the `lean` backend
of CORA.cpp is compared bit for bit with CORALean's `nearest` oracle, which rounds to nearest and is
deliberately unsound, on the inputs of the tests. That pins CORA.cpp's algorithms to CORALean's float
definitions; it does not make a result sound. The Eigen and torch backends agree with `lean` within
`tol`. Benchmark verdicts are not proofs: the linear verdict of RAND01 is checked again by the oracle
at a sound (outward-rounding) dtype; the hybrid and nonlinear families have no such check yet.
The figure's source is [`docs/coralean.tex`](docs/coralean.tex).

[`scripts/competition/`](scripts/competition/README.md) holds the CORA-COMP entry; see
[CONTRIBUTING.md](CONTRIBUTING.md) to work on the library.

<hr style="height: 1px;">

<img src="./docs/cora-logo.svg"/>
