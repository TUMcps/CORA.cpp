"""wheel_smoke_test - checks an installed corapp wheel: import, a reach on numpy, and torch if installed

Run against the installed package, not the build folder (cibuildwheel runs it after each wheel). It
imports cora, reaches a linear system from a zonotope on numpy (Eigen), and, where torch is installed,
the same on torch tensors through the backend that the package has for them, with a gradient.

Syntax:
          python scripts/wheel_smoke_test.py

Outputs:
          one line per check; the exit code is 0 if all of them hold
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import importlib.util
import os
import sys

import numpy as np


def main():
    # 1. the installed package, never a build folder on the path
    import cora
    from cora.dynamics import LinearSys
    from cora.sets import Zonotope

    where = os.path.dirname(cora.__file__)
    print(f"cora {cora.__version__} from {where}, compiled torch: {cora.has_torch}")
    # 2. a reach on numpy (Eigen)
    A = np.array([[-0.1, 1.0], [-1.0, -0.1]])
    X0 = Zonotope(np.array([1.0, 0.0]), 0.1 * np.eye(2))
    R = LinearSys(A).reach(X0, time_step=0.1, t_final=2.0, taylor_terms=6)
    final = np.asarray(R.time_point[-1].center)
    assert R.time_point[-1].dim == 2 and np.all(np.isfinite(final)), final
    print(f"eigen: {len(R.time_point)} time points, final center {final.round(4).tolist()}")
    # 3. torch tensors, with a gradient, where torch is installed
    if importlib.util.find_spec("torch") is None:
        print("torch: not installed, skipped")
        return 0
    import torch

    At = torch.tensor(A, requires_grad=True)
    with cora.backend("torch"):
        Rt = LinearSys(At).reach(Zonotope(torch.tensor([1.0, 0.0], dtype=torch.float64),
                                          0.1 * torch.eye(2, dtype=torch.float64)),
                                 time_step=0.1, t_final=2.0, taylor_terms=6)
    center = Rt.time_point[-1].center
    assert isinstance(center, torch.Tensor), type(center)
    assert np.allclose(center.detach().numpy(), final, rtol=1e-12, atol=1e-12)
    center.sum().backward()
    assert At.grad is not None and bool(torch.isfinite(At.grad).all())
    print(f"torch {torch.__version__}: the same reach, gradient {At.grad.flatten().tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
