"""example_arx_identify_02_gpu - identification and reachability of ARX models on the GPU

The runs live on a CUDA device: the candidates of the dynamic mode decomposition, their
simulations, the Levenberg-Marquardt fit (only its decisions on the host), and the exact output
sets of the linear ARX model are computed there; the gradient of the size of the sets by the
matrices of the model comes from autograd. Prints a note and returns without a CUDA device.
--long uses many more runs.

Syntax:
          PYTHONPATH=build python examples/python/example_arx_identify_02_gpu.py [--long]

Outputs:
          where the data lives, the error of the fit, the size of the sets and its gradient, times

See also: example_linear_arx_01
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import time

from cora import backend
from cora.dynamics import LinearARX, Trajectory
from cora.sets import Zonotope
import torch


parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="many more runs")
args = parser.parse_args()
if not torch.cuda.is_available():
    print("no CUDA device: nothing to show")
    raise SystemExit(0)
gpu = {"dtype": torch.float64, "device": "cuda"}
M, K = (20000, 50) if args.long else (1000, 50)

with backend("torch"):
    # System Dynamics -----------------------------------------------------------------------

    A = torch.tensor([[[-0.4, 0.6], [0.6, -0.4]], [[0.1, 0.0], [0.2, -0.5]]], **gpu)
    B = torch.tensor([[[0.0], [0.0]], [[0.3], [-0.7]], [[0.1], [0.0]]], **gpu)
    truth = LinearARX(A, B, 0.1)


    # Data -----------------------------------------------------------------------------------

    torch.manual_seed(0)
    u = torch.randn(M, K, 1, **gpu)
    y = torch.as_tensor(truth.simulate(torch.randn(M, 2, 2, **gpu), (K - 1) * 0.1, u).y)
    data = Trajectory(u=u, y=y + 1e-3 * torch.randn(M, 1, K, 2, **gpu), time_step=0.1)
    print("the runs live on", torch.as_tensor(data.y).device)


    # Identification -------------------------------------------------------------------------

    start = time.perf_counter()
    fit = LinearARX.identify(data, "opt", order=2)
    error = (torch.as_tensor(fit.A_bar) - A).abs().max().item()
    print(f"opt: largest error of A_bar {error:.3g} ({time.perf_counter() - start:.2f} s)")


    # Reachability and its gradient ----------------------------------------------------------

    start = time.perf_counter()
    Ag = torch.as_tensor(fit.A_bar).detach().clone().requires_grad_(True)
    model = LinearARX(Ag, torch.as_tensor(fit.B_bar).detach(), 0.1)
    Y0 = Zonotope(torch.tensor([1.0, 2.0, -1.0, 0.5], **gpu), 0.1 * torch.eye(4, **gpu))
    U = Zonotope(torch.zeros(1, **gpu), torch.ones(1, 1, **gpu))
    R = model.reach(Y0, (K - 1) * 0.1, input_set=U)
    size = sum(torch.as_tensor(Y.generators).abs().sum() for Y in R.time_point)
    size.backward()
    print(f"size of the sets {size.item():.4g}, its gradient by A_1 {Ag.grad[0].cpu().numpy()} "
          f"({time.perf_counter() - start:.2f} s)")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
