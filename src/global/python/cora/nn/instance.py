"""instance - the verdict on a network and a property given as files

    from cora.nn import verify_instance

    result = verify_instance("network.onnx", "property.vnnlib", timeout=60)
    result.status          # "unsat" (verified), "sat" (a counterexample) or "unknown"
    result.x, result.y     # the counterexample

See also: cora.nn.verify, cora.nn.NnVerifyOptions, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
from pathlib import Path


# what reading an ONNX network and checking a counterexample need beyond numpy
PACKAGES = ("onnx", "onnxruntime", "torch")


def verify_instance(onnx, vnnlib, timeout=60.0, options=None, *, backend="eigen", device="cpu"):
    """The verdict on the network of an ONNX file and the property of a VNN-LIB file within timeout
    seconds: a VerifyResult with status "unsat" (no input violates the property), "sat" (with a
    counterexample x, y) or "unknown". options: a NnVerifyOptions; backend: "eigen", "torch" (on
    device) or "auto"."""
    # what is missing, said before the files are read
    missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError("verify_instance reads ONNX files and checks counterexamples with the "
                          f"packages {', '.join(PACKAGES)}: pip install {' '.join(missing)}")
    # a field with parentheses names several networks, which load splits
    for path in (onnx, vnnlib):
        if "(" not in str(path) and not Path(path).is_file():
            raise FileNotFoundError(f"verify_instance: no file {path}")
    from . import verify

    return verify.verify(verify.load(str(onnx), str(vnnlib), backend, device), timeout, options)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
