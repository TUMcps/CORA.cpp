"""example_linear_sys_dt_conform_03_gpu - conformance synthesis with the data on the GPU

The test suite and the system live on a CUDA device: the general output model, the deviations and the cost are
computed there, only the linear program runs on the host. The cost carries the gradient of the
optimal value with respect to the parameters of the model. Prints a note and returns if the machine
has no CUDA device.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_sys_dt_conform_03_gpu.py

Outputs:
          where the data lives, the cost, its gradient by the parameters, the time

See also: example_linear_sys_dt_conform_02_gray_box
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import time

from cora import backend
from cora.dynamics import LinearSysDT, Trajectory
from cora.sets import Zonotope
import torch


if not torch.cuda.is_available():
    print("no CUDA device: nothing to show")
    raise SystemExit(0)
gpu = {"dtype": torch.float64, "device": "cuda"}
dt = 0.01


def pedestrian(p):
    """The pedestrian model of CORA's loadDynamics with the parameters p, on p's device."""
    z = torch.zeros((), **gpu)
    A = torch.stack([torch.stack([p[0], z, p[1], z]), torch.stack([z, p[0], z, p[1]]),
                     torch.stack([z, z, p[0], z]), torch.stack([z, z, z, p[0]])])
    B = torch.stack([torch.stack([p[2], z, z, z]), torch.stack([z, p[2], z, z]),
                     torch.stack([p[3], z, z, z]), torch.stack([z, p[3], z, z])])
    return LinearSysDT(A, dt, B=B, C=torch.eye(2, 4, **gpu), D=torch.eye(4, **gpu)[2:])


# Test Suite ---------------------------------------------------------------------------------

torch.manual_seed(0)
M, S, K = 8, 5, 10
p = torch.tensor([1.0, 0.01, 5e-5, 0.01], **gpu, requires_grad=True)
with backend("torch"):
    sys = pedestrian(p)
    u = torch.randn(M, K, 4, **gpu)
    x0 = 0.1 * torch.randn(M, 4, **gpu)
    with torch.no_grad():
        ys = [sys.simulate(x0, (K - 1) * dt, u=u + 0.2 * (2 * torch.rand(M, K, 4, **gpu) - 1)).y[:, 0]
              for _ in range(S)]
    suite = Trajectory(u=u, x=x0[:, None, None], y=torch.stack(ys, 1), time_step=dt)
    shape = Zonotope(torch.zeros(4, **gpu), torch.vstack([torch.eye(4, **gpu), torch.ones(1, 4, **gpu)]))


    # Conformance Synthesis --------------------------------------------------------------------

    start = time.perf_counter()
    result = sys.conform(suite, shape, input_set=shape)
    result.cost.backward()
    elapsed = time.perf_counter() - start


# Evaluation ---------------------------------------------------------------------------------

print(f"the suite lives on {suite.y.device}, the cost on {result.cost.device}")
print(f"cost {result.cost.item():.5f}, its gradient by p: {p.grad.cpu().numpy()}")
print(f"computation time of conform and the gradient: {elapsed:.3f} s")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
