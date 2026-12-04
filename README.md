# CORA++

CORA++ is a re-implementation of [CORA](https://cora.in.tum.de), the toolbox for continuous reachability analysis, in C++ and Python.
Runs on CPU and GPU, computes automatic gradients, and supports batch-wise evaluation.

Paper reference: `CORA++: A Tool for Fast and Learnable Reachability Analysis. Tobias Ladner, Matthias Althoff. TBD. 2026.`

Code Examples:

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

Examples can be found in `./examples`.

## Connection to CORALean

[CORALean](https://github.com/TUMcps/CORALean) is a Lean 4 formalization of CORA, whitch proves CORA down to the floating-point level.
We use CORALean here in CORA++ as an oracle to write unit tests against CORALean,
as the reachable set computed by both versions are identical to the last precision.
As the implementation is proven sound in CORALean,
We view this equivalence as a certificate on the correct implementation of the algorithms in CORA++.

![CORA.cpp and CORALean](docs/coralean.svg)



<hr style="height: 1px;">

<img src="./docs/cora-logo.svg"/>
