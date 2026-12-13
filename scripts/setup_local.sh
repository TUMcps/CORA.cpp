#!/usr/bin/env bash
# setup_local - creates the environment CORA.cpp builds and runs in, without root and Docker
#
# Linux and WSL2 only. Set CORACPP_ENV to use another environment name.
#
# Syntax:
#           scripts/setup_local.sh [--cpu] [--pre-push-hook]
#
# What it does:
#           finds (or installs, into ~/miniforge3) conda; creates the environment `coracpp`
#           from scripts/environment.yml; installs torch with pip (the CUDA build if there is an NVIDIA
#           GPU, else the CPU one, or --cpu to force it); and, when the repository is on a
#           slow drive (WSL's /mnt/c), writes .coracpp-build so that objects are built elsewhere.
#           With --pre-push-hook it also installs a git pre-push hook (off by default) that runs the checks of
#           CI's `checks` job (scripts/check_local.py --only checks, about 2 minutes) before every push.
#
# Afterwards:
#           scripts/with_env.sh scripts/build.sh     builds inside the environment

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
ENV_NAME="${CORACPP_ENV:-coracpp}"
FORCE_CPU=0
HOOK=0
for arg in "$@"; do
    case "$arg" in
        --cpu) FORCE_CPU=1 ;;
        --pre-push-hook) HOOK=1 ;;
    esac
done

echo "[setup] repository: $ROOT"

# --- conda -----------------------------------------------------------------------------
if command -v mamba >/dev/null 2>&1; then
    CONDA=mamba
elif command -v conda >/dev/null 2>&1; then
    CONDA=conda
elif [ -x "$HOME/miniforge3/bin/conda" ]; then
    CONDA="$HOME/miniforge3/bin/conda"
else
    echo "[setup] installing Miniforge into ~/miniforge3"
    installer="$(mktemp --suffix=.sh)"
    curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" -o "$installer"
    bash "$installer" -b -p "$HOME/miniforge3"
    rm -f "$installer"
    CONDA="$HOME/miniforge3/bin/conda"
fi
echo "[setup] using $CONDA"

# --- the environment ---------------------------------------------------------------------
if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[setup] updating environment $ENV_NAME"
    "$CONDA" env update -n "$ENV_NAME" -f "$SCRIPTS/environment.yml" --prune
else
    echo "[setup] creating environment $ENV_NAME"
    "$CONDA" env create -n "$ENV_NAME" -f "$SCRIPTS/environment.yml"
fi

# --- torch -------------------------------------------------------------------------------
if [ "$FORCE_CPU" = 0 ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    index="https://download.pytorch.org/whl/cu126"
    echo "[setup] installing torch (CUDA 12.6)"
else
    index="https://download.pytorch.org/whl/cpu"
    echo "[setup] installing torch (CPU)"
fi
"$CONDA" run -n "$ENV_NAME" --no-capture-output python -m pip install --quiet torch --index-url "$index"

# --- the code-quality tools (clang-format, clang-tidy, ruff; pinned in the requirements file) ---------
"$CONDA" run -n "$ENV_NAME" --no-capture-output python -m pip install --quiet -r "$SCRIPTS/requirements-quality.txt"

# --- a fast build directory when the sources are on a slow drive ------------------------
case "$ROOT" in
    /mnt/*)
        printf '%s\n' "$HOME/.cache/coracpp/build" > "$ROOT/.coracpp-build"
        echo "[setup] the repository is on a Windows drive: objects go to ~/.cache/coracpp/build (.coracpp-build)"
        ;;
esac

"$ROOT/scripts/with_env.sh" python -c "import torch; print('[setup] torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$ROOT/scripts/with_env.sh" python "$ROOT/scripts/setup_vscode.py"

# --- the optional pre-push hook: the checks of CI's `checks` job, nothing slower ----------------------
if [ "$HOOK" = 1 ]; then
    hook="$(git -C "$ROOT" rev-parse --git-path hooks/pre-push)"
    case "$hook" in /*) ;; *) hook="$ROOT/$hook" ;; esac
    printf '#!/usr/bin/env bash\n# installed by scripts/setup_local.sh --pre-push-hook; remove this file to turn it off\nexec "%s/scripts/with_env.sh" python "%s/scripts/check_local.py" --only checks\n' "$ROOT" "$ROOT" > "$hook"
    chmod +x "$hook"
    echo "[setup] pre-push hook: $hook (runs scripts/check_local.py --only checks; delete the file to remove it)"
else
    echo "[setup] optional: rerun with --pre-push-hook to run the CI checks before every git push"
fi

echo "[setup] done. Try: scripts/with_env.sh scripts/build.sh example_linear_reach_01_5dim"
echo "[setup] VS Code: open this folder (in WSL: 'WSL: Reopen Folder in WSL'), open an example, press F5"

# ----------------------------------------  END OF CODE  ----------------------------------------- #
