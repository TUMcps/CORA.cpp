"""example_nonlinear_param_01 - reachability of a nonlinear system with an uncertain parameter

A tank drains through a hole, x' = u - p sqrt(x), with the outflow coefficient p in [0.4, 0.5]. The
two algorithms bound the level for every value of p, random runs show how tight they are, and the
coefficient is estimated from measured runs.

Syntax:
          PYTHONPATH=build python examples/python/example_nonlinear_param_01.py

Outputs:
          the ranges of the level at the end, and the estimated coefficient

See also: example_nonlinear_reach_01_van_der_pol
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: examples/contDynamics/nonlinParamSys/example_nonlinearParam_reach_01_tank.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.dynamics import NonlinParamSys
from cora.sets import Interval, Zonotope
from cora.tensor import sqrt


# Parameters --------------------------------------------------------------------------------

# the level in [1.9, 2.1], the coefficient in [0.4, 0.5], for 2 time units
X0 = Zonotope(np.array([2.0]), np.array([[0.1]]))
P = Interval(np.array([0.4]), np.array([0.5]))
t_final = 2.0


# System ------------------------------------------------------------------------------------

tank = NonlinParamSys(lambda x, u, p: [0.3 - p[0] * sqrt(x[0])], dim=1, params=1)


# Reachability Analysis ---------------------------------------------------------------------

for alg in ("linearization", "param_linearization"):
    R = tank.reach(initial_set=X0, parameter_set=P, t_final=t_final, alg=alg, time_step=0.05)
    print(alg, R.time_point[-1].interval())


# Simulation --------------------------------------------------------------------------------

# the ends of 100 random runs
runs = tank.simulate_random(initial_set=X0, parameter_set=P, t_final=t_final, num_samples=100)
ends = np.asarray(runs.x)[:, 0, -1, 0]
print("random runs end in", ends.min(), ends.max())


# Estimation --------------------------------------------------------------------------------

data = tank.at([0.45]).simulate(initial_state=np.array([[2.0], [1.0]]), t_final=t_final,
                                time_step=0.1)
print("estimated coefficient", tank.estimate_parameter(data, multi_step=True))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
