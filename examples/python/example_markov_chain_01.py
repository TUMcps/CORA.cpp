"""example_markov_chain_01 - a Markov chain of a car on a road

The position and the velocity of a car are abstracted to cells, braking and accelerating to two
inputs. The transitions are built once by runs and once by reachable sets; the chain then gives the
probability of the positions over time, while the inputs change at random.

Syntax:
          PYTHONPATH=build python examples/python/example_markov_chain_01.py

Outputs:
          the probability of the positions at the end by both chains, and a figure

See also: example_linear_prob_01
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA's example needs the files of its car models

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.dynamics import LinearSys, MarkovChain, Partition
from cora.plotting import plot, plot_probability
from cora.sets import Interval, Zonotope


# Parameters --------------------------------------------------------------------------------

# cells of 5 m and 2 m/s, a step of 0.5 s, and the accelerations of the two inputs
field = Partition(np.array([[0.0, 60.0], [0.0, 10.0]]), [12, 5])
inputs = [Zonotope(np.array([-1.0]), np.array([[1.0]])), Zonotope(np.array([1.0]), np.array([[1.0]]))]
step = 0.5


# System ------------------------------------------------------------------------------------

car = LinearSys(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]))


# The Markov Chain --------------------------------------------------------------------------

chain = MarkovChain(field)
for u, U in enumerate(inputs):
    for c, X in enumerate(field.cell_zonotopes()):
        R = car.reach(initial_set=X, input_set=U, t_final=step, time_step=step / 5)
        chain.build_reach([R], u, c)


# Simulation --------------------------------------------------------------------------------

# the car starts between 0 and 10 m with 4 to 6 m/s and tends to neither input
X0 = Interval(np.array([0.0, 4.0]), np.array([10.0, 6.0]))
P = chain.simulate(initial_probability=chain.initial_probability(X0), initial_inputs=[0.5, 0.5],
                   steps=6)
print("positions after 3 s:", chain.marginal(P.time_point[-1], 0).round(3))
print("mean velocity at every position:", chain.mean_along(P.time_interval, 1, 0).round(2))


# Visualization -----------------------------------------------------------------------------

plot_probability(chain, P.time_point[-1], color="CORA:blue")
plot(field, filled=False)

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
