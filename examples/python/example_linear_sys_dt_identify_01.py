"""example_linear_sys_dt_identify_01 - identification of a linear system, discrete and continuous

Noisy runs of a damped oscillator with an input are recorded; identify fits a discrete-time system
[A c B] by dynamic mode decomposition ("dmd") and by the simulation fit ("opt"), and a
continuous-time system from the same data. The figure compares a run of each fit with the data.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_sys_dt_identify_01.py [--save FILE]

Outputs:
          the errors of the identified matrices, and the figure

See also: example_linear_sys_dt_conform_01_pedestrian
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

from cora.dynamics import LinearSys, LinearSysDT, Trajectory
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

# the truth, unknown to the identification: x' = A x + B u, sampled every 0.1
A_true = np.array([[-0.2, 1.0], [-1.0, -0.2]])
truth = LinearSys(A_true, [[0.0], [1.0]])
sampled = truth.linear_sys_dt(0.1)


# Data ---------------------------------------------------------------------------------------

rng = np.random.default_rng(0)
M, K = 5, 40
u = rng.uniform(-1, 1, (M, K, 1))
run = sampled.simulate(rng.uniform(-1, 1, (M, 2)), (K - 1) * 0.1, u=u)
x = np.asarray(run.x) + 1e-3 * rng.normal(size=(M, 1, K, 2))  # noisy measurements
data = Trajectory(u=u, x=x, t=run.t)


# Identification -----------------------------------------------------------------------------

dmd = LinearSysDT.identify(data, alg="dmd")
opt = LinearSysDT.identify(data, alg="opt")
cont, c = LinearSys.identify(data, alg="opt")


# Evaluation ---------------------------------------------------------------------------------

print("discrete A, dmd: largest error", np.abs(np.asarray(dmd.A) - np.asarray(sampled.A)).max())
print("discrete A, opt: largest error", np.abs(np.asarray(opt.A) - np.asarray(sampled.A)).max())
print("continuous A, opt: largest error", np.abs(np.asarray(cont.A) - A_true).max())
print("identified continuous A:\n", np.round(np.asarray(cont.A), 4))


# Visualization ------------------------------------------------------------------------------

fit = np.asarray(opt.simulate(x[:, 0, 0], (K - 1) * 0.1, u=u).x)
plt.plot(x[0, 0, :, 0], x[0, 0, :, 1], ".", color="tab:red", label="Measurements")
plt.plot(fit[0, 0, :, 0], fit[0, 0, :, 1], color="0.3", label="Identified model (opt)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()

if args.save:
    # save to the file given with --save, else show the window
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
