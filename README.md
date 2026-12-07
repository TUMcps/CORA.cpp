# CORA++

CORA++ is a re-implementation of [CORA](https://cora.in.tum.de), the toolbox for continuous reachability analysis, in C++ and Python.
Runs on CPU and GPU, computes automatic gradients, and supports batch-wise evaluation.

Paper reference: `CORA++: A Tool for Fast and Learnable Reachability Analysis. Tobias Ladner, Matthias Althoff. TBD. 2026.`

Code Examples:

C++:

```cpp
#include "cora/cora.h"
using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::plotting;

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

### C++ namespaces

The C++ code is split into modules, one namespace each, and Python has the same modules
(`cora.sets`, `cora.dynamics`, ...), so both languages read alike. A name lives in one module only.
Write `sets::Zonotope` or `cora::sets::Zonotope`, or put `using namespace cora::sets;` in your `.cpp`
file, as the example above does. Headers never contain `using namespace`.

| C++ namespace | Python module | What it holds |
|---|---|---|
| `cora::sets` | `cora.sets` | the sets (`Zonotope`, `Interval`, `Polytope`, matrix sets, ...) and the functions on sets (`plus`, `contains`, `intersect`, `unite`, `convex_hull`, `register_binary`, ...) |
| `cora::dynamics` | `cora.dynamics` | the systems, hybrid automata, `ReachProblem`, `ReachSet` and its variants, `Trajectory`, conformance and identification, the algorithms (`alg::Standard`, ...) and `register_algorithm` |
| `cora::nn` | `cora.nn` | `NeuralNetwork`, its verification and its training |
| `cora::nn::rl` | `cora.nn.rl` | agents, environments and the replay buffer |
| `cora::tensor` | `cora.tensor` | `Expr` (the symbolic states) with `sin`, `exp`, `sqrt`, ... on it; `cora::tensor::Tensor` is `cora::Tensor` |
| `cora::specification` | `cora.specification` | `Specification`, `Stl`, `StlExpr`, `StlInterval` |
| `cora::plotting` | `cora.plotting` | `plot`, `figure`, `Figure`, `save_tikz`, the colors |
| `cora` | `cora` | `Tensor` and its backends, the settings (backend, tolerance, checks, threads), `Rng` and the errors |

The tensor functions and constructors stand on the class: `Tensor::eye(2)`, `Tensor::zeros({3})`,
`Tensor::sin(t)`.

Python:

```python
from cora import Tensor
from cora.dynamics import LinearSys
from cora.plotting import plot
from cora.sets import Polytope, Zonotope
from cora.specification import Specification

A = Tensor([[-0.1, 1], [-1, -0.1]])                                    # x' = A x
X0 = Zonotope(Tensor([1, 0]), 0.1 * Tensor.eye(2))                     # center, generators
R = LinearSys(A).reach(X0, t_final=5.0, alg="standard", time_step=0.1)
spec = Specification.unsafe_set(Polytope(Tensor([[1, 0]]), Tensor([-0.75])))  # stay out of x1 <= -0.75
safe = spec.check(R.time_interval)
plot(R)                                                                # dims default to (0, 1)
```

### Imports

Each Python name lives in exactly one module. Import it from there:

| Module | What it holds |
|---|---|
| `cora.sets` | the sets (`Zonotope`, `Interval`, `Polytope`, ...) and the functions on sets (`plus`, `contains`, `intersect`, `unite`, `cart_prod`, `convex_hull`, `is_intersecting`, `isequal`, `generate_random`, `register_binary`) |
| `cora.dynamics` | the systems (`LinearSys`, `NonlinearSys`, ...), hybrid automata (`HybridAutomaton`, `Location`, `Transition`, `LinearReset`), `ReachProblem`, `ReachSet` and its variants, `Trajectory`, conformance and identification, `register_algorithm`, `mat_exp` |
| `cora.nn` | `NeuralNetwork`, verification (`NnVerifyOptions`, `VerifyResult`, `verify_strategies`, `vnncomp_options`; the helpers `vnnlib`, `onnx_network`, ...) and training (`OptimizerOptions`, `Loss`, `make_loss`) |
| `cora.nn.rl` | agents, environments, `ReplayBuffer`, `GymEnvironment` |
| `cora.tensor` | `Tensor`, the elementary functions (`sin`, `exp`, `sqrt`, ...), `Expr` (the symbolic state), `tensor_ops` |
| `cora.specification` | `Specification`, `Stl`, `StlExpr`, `StlInterval` |
| `cora.plotting` | `plot`, `plot_over_time`, `plot_rand_point`, `Figure`, `subplots`, `save_tikz`, `cora_color`, `use_cora_colors` |
| `cora` | the settings (`backend`, `checks`, `tolerance`, `default_tol`, `strict_gradients`, `set_num_threads`, `has_torch`, ...), `Rng`, the errors (`cora.errors`, `CORAError`, `CORAWarning`) and `Tensor` |

`import cora` imports all of them, so `cora.sets.Zonotope` works too. `Tensor` is the one name with two
homes: `from cora import Tensor` and `from cora.tensor import Tensor` are the same class. The
constructors stand on the class (`Tensor.eye(2)`, `Tensor.zeros(3)`, `Tensor.ones(2, 3)`,
`Tensor.randn(3)`); there is no `eye` function. Names that need libtorch (`cora.nn.Loss`,
`cora.nn.rl.Td3Agent`, ...) exist in a build with libtorch; without it, the module imports and reading
such a name raises an error that says so.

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
