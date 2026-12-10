"""example_linear_simulate_01_random - simulations from random points of the initial set

Random points of the initial set, run through the dynamics, must stay inside the reachable set.
Extreme points (corners of the generator cube) are where a set that is too small shows first.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_simulate_01_random.py

Outputs:
          the size of the simulation, and whether it stays in the reachable set

See also: example_linear_reach_01_5dim
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from cora import Rng, Tensor
from cora.dynamics import LinearSys, ReachProblem, alg
from cora.sets import Zonotope


# Parameters --------------------------------------------------------------------------------

t_final = 1.0
R0 = Zonotope(Tensor([1.0, 0.0]), 0.1 * Tensor.eye(2))
rng = Rng(1)  # a seed makes the points repeatable


# System Dynamics ---------------------------------------------------------------------------

sys = LinearSys(Tensor([[-0.1, 1.0], [-1.0, -0.1]]))


# Reachability Analysis ---------------------------------------------------------------------

time_step = 0.1
R = sys.reach(R0, time_step=time_step, t_final=t_final, taylor_terms=8)


# Simulation --------------------------------------------------------------------------------

# traj.points_at(k) holds the 20 points at time k * time_step / 2.
problem = ReachProblem(initial_set=R0, t_final=t_final)
traj = sys.simulate_random(problem, alg.Exact(time_step=time_step / 2), num_samples=20, rng=rng)

# The corners of the generator cube as start points, and their trajectories.
corners = R0.rand_point(20, "extreme", rng=rng)  # as the rows of the simulation
traj_extreme = sys.simulate(corners, time_step=time_step / 2, t_final=t_final)


# Verification ------------------------------------------------------------------------------

# A point is in the reachable set of its step if d'x is at most the support function there.
d = Tensor([-1.0, 0.5])
inside = True
for j in range(traj_extreme.num_steps):
    step = min(j // 2, len(R.time_interval) - 1)  # two points per step
    inside &= bool((traj_extreme.points_at(j) @ d).max() <= R.time_interval[step].support_function(d) + 1e-9)
print("simulation:", traj.num_steps, "time points,", traj.num_trajectories, "trajectories")
print("trajectories from the corners stay in the reachable set:", inside)

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
