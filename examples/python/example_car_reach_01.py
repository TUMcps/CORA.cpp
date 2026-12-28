"""example_car_reach_01 - the Markov chain of a car, from its hybrid automaton

A car accelerates, is held at the speed limit, brakes and stands: five locations. The transitions
of the cells of position and velocity are estimated once by runs and once by reachable sets; the
chain then gives the probability of the positions after 3 s.

Syntax:
          PYTHONPATH=build python examples/python/example_car_reach_01.py

Outputs:
          the probability of the positions at the end by both chains

See also: example_markov_chain_01
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m
# CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.dynamics import CarParameters, start_car_reach, start_car_reach_reach
from cora.sets import Interval


# Parameters --------------------------------------------------------------------------------

# 12 cells of 5 m and velocities in 5 cells, two inputs
p = CarParameters()
p.position_segments, p.velocity_segments, p.input_segments = 12, 5, 2


# The Markov Chains -------------------------------------------------------------------------

runs, sets = start_car_reach(p), start_car_reach_reach(p)


# Simulation --------------------------------------------------------------------------------

# the car starts between 0 and 5 m with 4 to 8 m/s and tends to neither input
X0 = Interval(np.array([0.0, 4.0]), np.array([5.0, 8.0]))
for name, chain in (("runs", runs.chain), ("reachable sets", sets.chain)):
    P = chain.simulate(initial_probability=chain.initial_probability(X0),
                       initial_inputs=[0.5, 0.5], steps=6)
    print(f"positions after 3 s by {name}:", chain.marginal(P.time_point[-1], 0).round(3))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
