"""example_linear_prob_01 - the laws of a linear system driven by white noise

A spiral with uncertain initial means, a bounded input and white noise: reach computes the laws of
the states as probabilistic zonotopes, random runs show them, and the figure shades their density.

Syntax:
          PYTHONPATH=build python examples/python/example_linear_prob_01.py

Outputs:
          the confidence set at the end, the share of the runs in it, and a figure

See also: example_linear_reach_01_5dim
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: examples/contDynamics/linProbSys/example_linProbSys_reach_01_2dim.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.dynamics import LinProbSys
from cora.plotting import plot_density
from cora.sets import ProbZonotope, Zonotope


# Parameters --------------------------------------------------------------------------------

# means in a box around (3, 3), the standard deviation 0.7, confidence sets of 3 sigma
X0 = ProbZonotope(Zonotope(np.array([3.0, 3.0]), 0.1 * np.eye(2)), 0.7 * np.eye(2), 3.0)
U = Zonotope(np.zeros(2), 0.1 * np.eye(2))


# System ------------------------------------------------------------------------------------

sys = LinProbSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.eye(2), 0.7 * np.eye(2))


# Reachability Analysis ---------------------------------------------------------------------

R = sys.reach(initial_set=X0, input_set=U, t_final=2.5, time_step=0.05)
last = R.time_point[-1].interval()
print("confidence set at the end:", last)


# Simulation --------------------------------------------------------------------------------

# the share of 1000 random runs that end in the confidence set
runs = sys.simulate_random(initial_set=X0, input_set=U, t_final=2.5, num_samples=1000)
ends = np.asarray(runs.x)[:, 0, -1]
inside = np.all((ends >= last.inf) & (ends <= last.sup), axis=1)
print(inside.sum(), "of 1000 runs end in it")


# Visualization -----------------------------------------------------------------------------

plot_density(R, label="density")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
