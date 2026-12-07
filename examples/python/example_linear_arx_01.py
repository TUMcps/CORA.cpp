"""example_linear_arx_01 - a linear ARX model: from a state-space system, from data, its reach sets

A two-mass system with an input, disturbances and noise is converted to the equivalent ARX model
of the input [u; w; v] (observer form, the least order); a model of that order is identified from
noisy runs of the output; the exact output sets of the identified model under the input set are
computed, and the figure shows them with the measured outputs of a run. --long uses more runs.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_arx_01.py [--long] [--save FILE]

Outputs:
          the order of the model, the errors of the fits, the coverage, the figure

See also: example_nonlinear_arx_01, example_arx_identify_02_gpu
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

from cora import Tensor
from cora.dynamics import LinearARX, LinearSysDT, Trajectory
from cora.sets import Zonotope
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="more runs, a longer horizon")
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

# two masses on springs, the position of the first one measured, sampled every 0.1
A = [[0.98, 0.1, 0.01, 0.0], [-0.4, 0.85, 0.2, 0.01], [0.01, 0.0, 0.98, 0.1],
     [0.2, 0.01, -0.4, 0.85]]
sys = LinearSysDT(A, 0.1, B=[[0.0], [0.1], [0.0], [0.0]], C=[[1.0, 0.0, 0.0, 0.0]])
equivalent = sys.linear_arx()
print(f"equivalent ARX model: order {equivalent.order}, inputs {equivalent.input_dim} ([u; w; v])")


# Data ---------------------------------------------------------------------------------------

rng = np.random.default_rng(0)
M, K = (200, 80) if args.long else (20, 30)
u = rng.uniform(-1, 1, (M, K, 1))
y = np.asarray(sys.simulate(rng.uniform(-1, 1, (M, 4)), (K - 1) * 0.1, u=u).y)
data = Trajectory(u=u, y=y + 1e-4 * rng.normal(size=y.shape), time_step=0.1)


# Identification -----------------------------------------------------------------------------

p = equivalent.order
for alg in ("dmd", "opt"):
    fit = LinearARX.identify(data, alg, order=p)
    run = np.asarray(fit.simulate(y[:, 0, :p], (K - 1) * 0.1, u).y)
    print(f"{alg}: largest output error {np.abs(run - y).max():.3g}")


# Reachability -------------------------------------------------------------------------------

# the first p outputs of the first run known to 0.01, inputs in [-1, 1]
Y0 = Zonotope(Tensor(y[0, 0, :p, 0]), 0.01 * Tensor.eye(p))
R = fit.reach(Y0, (K - 1) * 0.1, input_set=Zonotope(Tensor([0.0]), Tensor.eye(1)))
inside = sum(bool(np.all(R.time_point[k].contains(y[0, 0, k][None], tol=1e-6))) for k in range(K))
print(f"measured outputs in their sets: {inside} of {K}")


# Visualization ------------------------------------------------------------------------------

t = np.arange(K) * 0.1
bounds = np.array([[-Y.support_function(Tensor([-1.0])), Y.support_function(Tensor([1.0]))]
                   for Y in R.time_point], dtype=float).reshape(K, 2)
plt.fill_between(t, bounds[:, 0], bounds[:, 1], color="0.85", label="Reachable outputs")
plt.plot(t, y[0, 0, :, 0], ".", color="tab:red", label="Measured outputs")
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
