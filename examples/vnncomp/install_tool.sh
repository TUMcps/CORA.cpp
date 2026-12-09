#!/bin/bash
# install_tool - runs once on the worker to install CORA.cpp for VNN-COMP
#
# VNN-COMP's tool interface. Installs the build tools if the image lacks them (apt, needs root or
# a passwordless sudo), makes a Python environment with torch and the VNN-COMP requirements
# (scripts/requirements-vnncomp.txt), builds the Python package against that torch, and checks
# that the package imports and the front end loads. torch is the CUDA build when the node has a
# GPU (nvidia-smi works), else the CPU one. The interpreter is written to <build>/vnncomp-python,
# which prepare_instance.sh and run_instance.sh read. The checkout is made readable for every user,
# since the instances may run as another one.
#
# Syntax:
#           install_tool.sh [version]
#
# Inputs:
#           version - the interface version string, "v1" by default
#           CORACPP_BUILD - environment variable: the build directory; optional, default: build/python-torch
#           CORACPP_VNNCOMP_VENV - environment variable: the environment to create; optional, default: .venv
#           CORACPP_VNNCOMP_PYTHON - environment variable: an interpreter that has torch (3.10 or
#             newer); optional, no environment is created and the requirements are installed into it
#           CORACPP_VENV_TORCH_INDEX - environment variable: where pip gets torch; optional, default:
#             the PyTorch index of the CPU or the CUDA wheels
#           CORACPP_JOBS - environment variable: the number of build jobs; optional, default: the
#             number of cores

# Authors:       Claude Sonnet 5.5
# Written:       09-December-2026
# Last update:   09-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set -eu

VERSION="${1:-v1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="${CORACPP_BUILD:-$ROOT/build/python-torch}"
echo "Installing CORA.cpp for VNN-COMP (interface $VERSION)"

# the build tools; Eigen is fetched by CMake when it is not installed
missing=""
command -v g++ >/dev/null || missing="$missing g++"
command -v cmake >/dev/null || missing="$missing cmake"
command -v ninja >/dev/null || missing="$missing ninja-build"
if [ -z "${CORACPP_VNNCOMP_PYTHON:-}" ]; then
    command -v python3 >/dev/null || missing="$missing python3"
    python3 -c "import venv, ensurepip" 2>/dev/null || missing="$missing python3-venv"
fi
# the headers of the interpreter that builds the package (a venv uses those of its base Python)
has_headers='import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))'
"${CORACPP_VNNCOMP_PYTHON:-python3}" -c "$has_headers" 2>/dev/null || missing="$missing python3-dev"

if [ -n "$missing" ]; then
    # the platform runs the installation as the same user as the instances, so apt needs the
    # node's passwordless sudo
    if [ "$(id -u)" -eq 0 ]; then
        as_root=""
    elif sudo -n true 2>/dev/null; then
        as_root="sudo -n"
    else
        echo "missing:$missing; install them, or give the installing user root or sudo"
        exit 1
    fi
    echo "installing:$missing"
    $as_root apt-get update -qq
    # shellcheck disable=SC2086
    $as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $missing >/dev/null
fi

# the interpreter: the one given, else an environment of its own
if [ -n "${CORACPP_VNNCOMP_PYTHON:-}" ]; then
    PYTHON="$CORACPP_VNNCOMP_PYTHON"
else
    VENV="${CORACPP_VNNCOMP_VENV:-$ROOT/.venv}"
    [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
    PYTHON="$VENV/bin/python"
    # the pip of an older Python cannot install torch's dependencies from the PyTorch index
    "$PYTHON" -m pip install -q --upgrade pip
    # torch from the PyTorch index alone: pip takes the highest version over all indexes
    index="${CORACPP_VENV_TORCH_INDEX:-}"
    if [ -z "$index" ]; then
        index="https://download.pytorch.org/whl/cpu"
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
            index="https://download.pytorch.org/whl/cu126"
        fi
    fi
    echo "torch from $index"
    "$PYTHON" -m pip install -q torch --index-url "$index"
fi
"$PYTHON" -m pip install -q numpy -r "$ROOT/scripts/requirements-vnncomp.txt"
"$PYTHON" -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# the Python package against the torch of that interpreter
g++ --version | head -1
rm -f "$BUILD/CMakeCache.txt" # configured afresh: another torch may be cached
cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCORACPP_TORCH=ON \
      -DCORACPP_PYTHON=ON -DPython3_EXECUTABLE="$PYTHON" >/dev/null
cmake --build "$BUILD" --parallel "${CORACPP_JOBS:-$(nproc)}" --target python
printf '%s' "$PYTHON" > "$BUILD/vnncomp-python"

# what the worker will run on: the package imports, and the front end of the verifier loads
PYTHONPATH="$BUILD" "$PYTHON" -c "import cora, cora.nn.verify, cora.nn.vnnlib, cora.nn.onnx_network; print('cora', cora.__file__)"

# the instances may run as another user than the install
chmod -R a+rX "$ROOT"

# ----------------------------------------  END OF CODE  ----------------------------------------- #
