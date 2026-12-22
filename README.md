# CORA++

[![TUMcps - CORA++](https://img.shields.io/static/v1?label=TUMcps&message=CORA%2B%2B&color=4596FF&logo=github)](https://github.com/TUMcps/CORA.cpp)
[![CI](https://img.shields.io/github/actions/workflow/status/TUMcps/CORA.cpp/ci.yml?event=merge_group&label=CI)](https://github.com/TUMcps/CORA.cpp/actions/workflows/ci.yml?query=event%3Amerge_group)

CORA++ is a re-implementation of [CORA](https://cora.in.tum.de), the toolbox for continuous reachability analysis, in C++ and Python.
It runs on CPU and GPU, computes automatic gradients, and supports batch-wise evaluation.

Paper reference: `CORA++: A Tool for Fast and Learnable Reachability Analysis. Tobias Ladner, Matthias Althoff. TBD. 2026.`

## Modules

| C++ | Python | What it holds |
|---|---|---|
| `cora::sets` | `cora.sets` | set representations and the operations on them |
| `cora::dynamics` | `cora.dynamics` | dynamic systems and their reachability analysis, simulation, verification, conformance checking and identification |
| `cora::nn` | `cora.nn` | neural networks: evaluation, verification, training and reinforcement learning |
| `cora::specification` | `cora.specification` | specifications, including signal temporal logic |
| `cora::tensor` | `cora.tensor` | tensors, symbolic expressions and elementary functions |
| `cora::plotting` | `cora.plotting` | plots of sets and reachable sets, exported as TikZ or SVG |
| `cora` | `cora` | global settings, random numbers and errors |

## Install

### From PyPI (planned)

```bash
pip install corapp            # import cora; torch is used if installed (any version, CPU or CUDA)
```

The wheels have no libtorch built in: torch tensors run through a backend written in Python
([docs/backend.md](docs/backend.md)), slower than the compiled one on small problems. For the compiled
torch backend, build from source as below.

### From source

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

## Examples and Help

Examples can be found in `./examples`. In Python, `cora.help()` gives an overview of what is available, and e.g. `cora.help(LinearSys.reach)` explains one function, including the algorithms you can choose and their options.

Advanced users can also define their own [algorithms](docs/adding_an_algorithm.md) and [backends](docs/backend.md).

## Connection to CORALean

[CORALean](https://github.com/TUMcps/CORALean) is a Lean 4 formalization of CORA, which proves CORA down to the floating-point level.
We use CORALean in CORA++ as an oracle for the unit tests,
as the reachable sets computed by both versions are identical to the last bit.
As the implementation is proven sound in CORALean,
we view this equivalence as a certificate of the correct implementation of the algorithms in CORA++.
The certificates come with the backend `lean` only (float64, round to nearest) and hold up to rounding errors;
`eigen`, `torch` and registered backends run the same algorithms within a tolerance.
For a certified result, use `lean`.

![CORA.cpp and CORALean](docs/coralean.svg)



<hr style="height: 1px;">

<img src="./docs/cora-logo.svg"/>
