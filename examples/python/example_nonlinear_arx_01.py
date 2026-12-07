"""example_nonlinear_arx_01 - a nonlinear ARX model: identified from data, its reachable outputs

A nonlinear ARX model of order 2 produces noisy runs; y(k) = Theta phi(window, inputs) is identified
with quadratic templates; the reachable outputs of the fit from an uncertain start under an input
set (each step linearized, the Lagrange remainder added) are drawn with runs of the true model.
--long uses more runs and samples.

Syntax:
          PYTHONPATH=build python examples/python/example_nonlinear_arx_01.py [--long] [--save FILE]

Outputs:
          the error of the fit, the share of runs inside, the figure

See also: example_linear_arx_01, example_nonlinear_sys_dt_identify_01
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

from cora import Tensor
from cora.dynamics import NonlinearARX, Trajectory
from cora.sets import Zonotope
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="more runs and samples")
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

# y(k) = 0.6 y(k-1) - 0.2 y(k-2) + 0.1 y(k-1)^2 + 0.5 u(k) + 0.1 u(k-1) y(k-2)
truth = NonlinearARX(lambda y, u: [0.6 * y[1] - 0.2 * y[0] + 0.1 * y[1] * y[1] + 0.5 * u[2]
                                   + 0.1 * u[1] * y[0]], 1, 1, 2, 0.1)


# Data ---------------------------------------------------------------------------------------

rng = np.random.default_rng(0)
M, K, samples = (50, 30, 2000) if args.long else (10, 30, 200)
u = rng.uniform(-1, 1, (M, K, 1))
y = np.asarray(truth.simulate(rng.uniform(-1, 1, (M, 2, 1)), (K - 1) * 0.1, u).y)
data = Trajectory(u=u, y=y + 1e-3 * rng.normal(size=y.shape), time_step=0.1)


# Identification -----------------------------------------------------------------------------

fit = NonlinearARX.identify(data, "opt", order=2, basis="quad", input_affine=False)
w, v = rng.uniform(-1, 1, (100, 2)), rng.uniform(-1, 1, (100, 3))
print("opt: largest error of f",
      np.abs(np.asarray(fit.next_output(w, v)) - np.asarray(truth.next_output(w, v))).max())


# Reachability -------------------------------------------------------------------------------

Y0 = Zonotope(Tensor([0.5, -0.2]), 0.05 * Tensor.eye(2))
U = Zonotope(Tensor([0.0]), 0.1 * Tensor.eye(1))
R = fit.reach(Y0, 1.0, input_set=U)
runs = np.asarray(truth.simulate(0.05 * rng.uniform(-1, 1, (samples, 2, 1)) + [[0.5], [-0.2]],
                                 1.0, 0.1 * rng.uniform(-1, 1, (samples, 11, 1))).y)[:, 0, :, 0]
inside = np.asarray(R.time_point[-1].contains(runs[:, -1:], tol=1e-6)).sum()
print(f"runs of the true model in the last set: {inside} of {samples}")


# Visualization ------------------------------------------------------------------------------

t = np.arange(11) * 0.1
bounds = np.array([[-Y.support_function(Tensor([-1.0])), Y.support_function(Tensor([1.0]))]
                   for Y in R.time_point], dtype=float).reshape(11, 2)
plt.fill_between(t, bounds[:, 0], bounds[:, 1], color="0.85", label="Reachable outputs")
plt.plot(t, runs[:50].T, color="tab:red", linewidth=0.5)
plt.xlabel("t")
plt.ylabel("y")
plt.legend()

if args.save:
    # save to the file given with --save, else show the window
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
