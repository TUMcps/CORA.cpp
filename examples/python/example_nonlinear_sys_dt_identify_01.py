"""example_nonlinear_sys_dt_identify_01 - identification of nonlinear systems, discrete and continuous

Short noisy runs of CORA's discrete-time example and runs of the van der Pol oscillator; identify
fits x+ = Theta phi(x) with the trigonometric templates by "dmd", "opt", "sparse" (SINDy) and
"nested", and x' = Theta phi(x) of the oscillator with templates written in Python. The figure
compares a run of the "opt" fit of the oscillator with the data. --long uses more runs.

Syntax:
          PYTHONPATH=build python examples/python/example_nonlinear_sys_dt_identify_01.py [--long] [--save FILE]

Outputs:
          the one-step errors of the fits and their times, the error of the runs, the figure

See also: example_linear_arx_01, example_nonlinear_arx_01
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import time

from cora import NonlinearSys, NonlinearSysDT, Trajectory
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="more runs")
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

# CORA's example: x+ = (0.99 x1 + 0.2 x2, -0.1 x1 + 0.5 x2 / (1 + x2^2)), dt = 1
truth = NonlinearSysDT(lambda x: [0.99 * x[0] + 0.2 * x[1],
                                  -0.1 * x[0] + 0.5 * x[1] / (1.0 + x[1] * x[1])], 2, 1.0)


# Data ---------------------------------------------------------------------------------------

rng = np.random.default_rng(0)
M, K = (400, 6) if args.long else (100, 4)
x = np.asarray(truth.simulate(rng.uniform(-3, 3, (M, 2)), K - 1).points()).transpose(1, 0, 2)
data = Trajectory(x=(x + 1e-4 * rng.normal(size=x.shape))[:, None], time_step=1.0)
fresh = np.asarray(truth.simulate(rng.uniform(-3, 3, (20, 2)), K - 1).points()).reshape(-1, 2)


# Identification -----------------------------------------------------------------------------

for alg, options in (("dmd", {}), ("opt", {}), ("sparse", {"threshold": 1e-3}), ("nested", {})):
    start = time.perf_counter()
    fit = NonlinearSysDT.identify(data, alg, **options)
    error = np.abs(np.asarray(fit.next_state(fresh)) - np.asarray(truth.next_state(fresh))).max()
    print(f"{alg}: largest one-step error {error:.3g} ({time.perf_counter() - start:.2f} s)")

# the van der Pol oscillator, sampled every 0.05, with the templates of its terms
vdp = NonlinearSys(lambda x: [x[1], (1.0 - x[0] * x[0]) * x[1] - x[0]], 2)
xs = np.asarray(vdp.simulate(initial_state=rng.uniform(-2, 2, (10, 2)), t_final=2.0,
                             time_step=0.05, max_step=0.005).points())
xs = xs.transpose(1, 0, 2)  # (runs, time, states)
fit = NonlinearSys.identify(Trajectory(x=xs[:, None], time_step=0.05), "opt",
                            phi=lambda x, u: [x[0], x[1], x[0] * x[0] * x[1], 1.0])
run = np.asarray(fit.simulate(initial_state=xs[:, 0], t_final=2.0, time_step=0.05,
                              max_step=0.005).points()).transpose(1, 0, 2)
print("van der Pol, opt: largest error of the runs", np.abs(run - xs).max())


# Visualization ------------------------------------------------------------------------------

plt.plot(xs[0, :, 0], xs[0, :, 1], ".", color="tab:red", label="Measurements")
plt.plot(run[0, :, 0], run[0, :, 1], color="0.3", label="Identified model (opt)")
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
