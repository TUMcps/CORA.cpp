"""example_linear_sys_dt_conform_01_pedestrian - reachset conformance synthesis of a pedestrian

CORA's pedestrian model (loadDynamics): a point mass whose acceleration is the input, the measured
positions carrying noise, which enters as extra inputs through D. Test cases are simulated with
inputs and noise from sets unknown to the synthesis; conform finds the smallest sets of the shape of
an estimate whose reachable outputs hold every measurement. The figure shows, for one test case,
the measured positions and the bounds of the reachable outputs of the conformant sets over time.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_sys_dt_conform_01_pedestrian.py [--save FILE]

Outputs:
          the cost and scaling factors, the conformance check, and the figure

See also: example_linear_sys_dt_conform_02_gray_box, example_linear_sys_dt_identify_01
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      04-December-2026 (Tobias Ladner)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import time

from cora.dynamics import LinearSysDT, Trajectory
from cora.sets import Zonotope
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

dt = 0.01
A = np.eye(4) + dt * np.eye(4, k=2)                   # x = (position, velocity)
B = np.hstack([np.vstack([5e-5 * np.eye(2), dt * np.eye(2)]), np.zeros((4, 2))])
sys = LinearSysDT(A, dt, B=B, C=np.eye(2, 4), D=np.eye(2, 4, k=2))  # input = (accel., noise)


# Test Suite ---------------------------------------------------------------------------------

rng = np.random.default_rng(1)
M, S, K = 4, 5, 15
u = rng.uniform(-1, 1, (M, K, 4))                     # the nominal inputs of the test cases
x0 = rng.uniform(-1, 1, (M, 4))
radius = np.array([0.2, 0.2, 0.05, 0.05])             # unknown: inputs up to 0.2, noise up to 0.05
ys = [np.asarray(sys.simulate(x0 + 0.01 * rng.uniform(-1, 1, (M, 4)), (K - 1) * dt,
                              u=u + radius * rng.uniform(-1, 1, (M, K, 4))).y)[:, 0]
      for _ in range(S)]
suite = Trajectory(u=u, x=x0[:, None, None], y=np.stack(ys, 1), time_step=dt)


# Conformance Synthesis ----------------------------------------------------------------------

shape = Zonotope(np.zeros(4), np.vstack([np.eye(4), np.ones((1, 4))]))
start = time.perf_counter()
result = sys.conform(suite, shape, input_set=shape)
print(f"computation time of conform: {time.perf_counter() - start:.3f} s")


# Evaluation ---------------------------------------------------------------------------------

print(f"cost (interval norm of the output sets): {result.cost:.4f}")
print("scaling factors of R0 and U:", np.round(np.asarray(result.scaling), 4))
sets = result.sets
check = sys.isconform(suite, sets.initial_set, input_set=sets.input_set)
print(f"every measurement in its reachable set: {check.conform}")


# Visualization ------------------------------------------------------------------------------

# the reachable outputs of test case 0 from its initial state under its nominal input
R = sys.reach(sets.initial_set + x0[0], (K - 1) * dt, input_set=sets.input_set, input=u[0])
Y = sys.output_set(R, input_set=sets.input_set, input=u[0])
low = np.array([np.asarray(S.interval().inf).ravel() for S in Y.time_point])
high = np.array([np.asarray(S.interval().sup).ravel() for S in Y.time_point])
t = dt * np.arange(K)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, ax in enumerate(axes):
    ax.fill_between(t, low[:, i], high[:, i], color="0.8", label="Reachable outputs")
    for s in range(S):
        ax.plot(t, suite.y[0, s, :, i], ".", color="tab:red",
                label="Measurements" if s == 0 else None)
    ax.set_xlabel("time")
    ax.set_ylabel(f"position {i + 1}")
axes[0].legend(fontsize=8)

if args.save:
    # save to the file given with --save, else show the window
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
