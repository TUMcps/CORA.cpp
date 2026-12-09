"""example_linear_learn_02_conformal - a learned linear model with a conformal guarantee on a nonlinear system

Noisy trajectories of a damped pendulum (a nonlinear system) start in a known set. A linear model
x' = A x is learned from some of them, and its reachable set is computed. The model is wrong where
the pendulum is nonlinear, so the reachable set alone misses trajectories. Split conformal
prediction repairs that from held-out calibration trajectories: the score of a trajectory is how far
it leaves the reachable intervals at its worst time, and enlarging the intervals by the (1 - alpha)
quantile of the scores makes a new trajectory stay inside with probability at least 1 - alpha,
whatever the error of the model is, as long as trajectories are exchangeable.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_learn_02_conformal.py [--save FILE]

Outputs:
          the learned matrix, the conformal radius, the coverage on test trajectories, and the figure

See also: example_linear_learn_01_dynamics, example_nonlinear_reach_01_vanDerPol
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import math

from cora import Rng, set_default_backend, Tensor
from cora.dynamics import LinearSys, NonlinearSys, Trajectory
from cora.plotting import plot, use_cora_colors
from cora.sets import Interval, Zonotope
from cora.tensor import sin
import torch


parser = argparse.ArgumentParser()
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


set_default_backend("torch")  # the matrix A is a torch parameter


# Parameters --------------------------------------------------------------------------------

time_step = 0.1
t_final = 3.0
X0 = Zonotope(Tensor([1.2, 0.0]), 0.2 * Tensor.eye(2))
alpha = 0.1        # the miss rate: coverage of at least 1 - alpha is guaranteed
noise = 0.01       # standard deviation of the measurement noise


# Ground Truth ------------------------------------------------------------------------------

# The damped pendulum, unknown to the learner; its states are the angle and the angular velocity.
pendulum = NonlinearSys(lambda x: [x[1], -sin(x[0]) - 0.2 * x[1]], 2)


def measure(count, seed):
    """Noisy trajectories from `count` random points of X0; x is (count, 1, steps + 1, 2)."""
    x0 = X0.rand_point(count, rng=Rng(seed))  # the points as rows
    truth = pendulum.simulate(x0, time_step=time_step, t_final=t_final)
    generator = torch.Generator().manual_seed(seed)
    # drawn on the CPU, so the data are the same on every device, then moved to the trajectory's
    draws = torch.randn(truth.x.shape, generator=generator, dtype=truth.x.dtype)
    x = truth.x + noise * draws.to(truth.x.device)
    return Trajectory(x=x, time_step=time_step)


train, calibration, test = measure(30, 1), measure(200, 2), measure(1000, 3)


# Learning ----------------------------------------------------------------------------------

# Fit A so that the trajectories of x' = A x from the measured start points match the measurements.
torch.manual_seed(0)
A = torch.nn.Parameter((0.1 * torch.randn(2, 2, dtype=train.x.dtype)).to(train.x.device))
optimizer = torch.optim.Adam([A], lr=0.02)
for step in range(400):
    optimizer.zero_grad()
    run = LinearSys(A).simulate(train.points_at(0), time_step=time_step, t_final=t_final)
    loss = ((run.x - train.x) ** 2).mean()
    loss.backward()
    optimizer.step()
print(f"learned A: {A.detach().cpu().numpy().round(2).tolist()}, fit error {loss.item():.5f}")

with torch.no_grad():
    R = LinearSys(A).reach(X0, time_step=time_step, t_final=t_final, taylor_terms=6)
inf = torch.stack([Z.interval().inf for Z in R.time_point])[None, None]  # (1, 1, steps + 1, 2)
sup = torch.stack([Z.interval().sup for Z in R.time_point])[None, None]


# Conformal Prediction ----------------------------------------------------------------------

def scores(trajectories):
    """How far every one of the trajectories leaves the reachable intervals at its worst time."""
    x = trajectories.x  # (N, 1, steps + 1, 2)
    outside = torch.relu(inf - x) + torch.relu(x - sup)
    return outside.amax(dim=(1, 2, 3))


# The ceil((n + 1) (1 - alpha)) / n quantile of the calibration scores.
n = calibration.num_trajectories
level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
radius = torch.quantile(scores(calibration), level, interpolation="higher").item()


# Evaluation --------------------------------------------------------------------------------

covered = (scores(test) <= radius).double().mean().item()
plain = (scores(test) <= 0).double().mean().item()
print(f"conformal radius: {radius:.4f}")
print(f"coverage of the reachable set alone: {plain:.3f}")
# The guarantee is on average over calibration sets: one set of 200 varies by about +-0.02.
print(f"coverage with the conformal radius: {covered:.3f} (target {1 - alpha:.2f})")


# Visualization -----------------------------------------------------------------------------

use_cora_colors("CORA:contDynamics")
fig, (phase, histogram) = plt.subplots(1, 2, figsize=(11, 4.5))

plt.sca(phase)
plot(Trajectory(x=test.x[:40], time_step=time_step), color="0.3", line_width=0.6, zorder=5,
     label="Test trajectories")
for k in range(len(R.time_point)):
    plot(Interval(inf[0, 0, k] - radius, sup[0, 0, k] + radius), filled=False,
              color="CORA:red", label="Enlarged by the conformal radius" if k == 0 else None)
plot(R, label="Reachable set of the learned model")
plot(X0, label="Initial set")
phase.set_xlabel("angle")
phase.set_ylabel("angular velocity")
phase.legend(loc="upper center", fontsize=8)

histogram.hist(scores(calibration).cpu().numpy(), bins=30, color="0.7", label="Calibration scores")
histogram.axvline(radius, color="tab:red", label=f"Quantile at {1 - alpha:.0%}: {radius:.3f}")
histogram.set_xlabel("largest distance to the reachable intervals")
histogram.legend(fontsize=8)

if args.save:
    # save to the file given with --save, else show the window
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
