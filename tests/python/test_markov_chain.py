"""test_markov_chain - Markov chains in Python

  HAND       a chain of two cells, built by points and by its matrices, over two steps
  ERROR      a cell that is not there
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/@markovchain/markovchain.m
# CORA: discrDynamics/@markovchain/build.m
# CORA: discrDynamics/@markovchain/build_reach.m
# CORA: discrDynamics/@markovchain/convertTransitionMatrix.m
# CORA: discrDynamics/@markovchain/get.m
# CORA: discrDynamics/@markovchain/plot.m
# CORA: discrDynamics/@markovchain/plotP.m
# CORA: discrDynamics/@markovchain/plot_reach.m
# CORA: discrDynamics/@markovchain/stretch.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/initialProbability.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/plot.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class MarkovChain(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_build_and_simulate(self):
        # input 0 moves up a cell, input 1 holds; the last cell is left to the outside
        chain = cora.dynamics.MarkovChain(FIELD)
        for cell in (0, 1):
            x = cell + 0.5
            chain.build([[x + 1]], [[x], [x + 1]], 0, cell)
            chain.build([[x]], [[x]], 1, cell)
        self.assertEqual((chain.nr_of_states, chain.nr_of_inputs), (3, 2))
        np.testing.assert_allclose(chain.T(0), [[1, 0, 1], [0, 0, 0], [0, 1, 0]])
        P = chain.simulate(initial_probability=[0.0, 1.0, 0.0], initial_inputs=[1.0, 0.0], steps=2)
        np.testing.assert_allclose(P.time_interval[0].sum(axis=1), [0, 0.5, 0.5])
        np.testing.assert_allclose([p.sum() for p in P.time_point], 1.0)
        np.testing.assert_allclose(chain.marginal(P.time_point[1], 0), [0.0, 1.0])
        with self.assertRaises(cora.errors.OutOfDomain):
            chain.build([[0.5]], [[0.5]], 0, 2)

    def test_the_other_operations(self):
        # the same chain by its matrices
        up, hold = np.array([[1.0, 0, 1], [0, 0, 0], [0, 1, 0]]), np.eye(3)
        chain = cora.dynamics.MarkovChain(FIELD, [up, hold], [up, hold])
        np.testing.assert_allclose(chain.stretch(2).T(0), up @ up)
        self.assertEqual(chain.joint(0.2).T.shape, (6, 6))
        p = chain.initial_probability(cora.sets.Interval(np.array([0.5]), np.array([1.5])))
        np.testing.assert_allclose(p, [0, 0.5, 0.5])
        P = chain.follow(np.array([[0.5], [1.5]]), np.array([0.5]), [1])
        np.testing.assert_allclose(P.time_interval[0][:, 1], [0, 0.5, 0.5])
        np.testing.assert_allclose(chain.mean_along(P.time_interval, 0, 0), [0.5, 1.5])

    def test_reachable_sets_and_plots(self):
        # x' = u from the cell [0, 1] x [0, 1] with u = (0.5, 0) for a step of 1
        field = cora.dynamics.Partition([[0.0, 1.0, 2.0], [0.0, 1.0]])
        chain = cora.dynamics.MarkovChain(field)
        cell = cora.sets.Zonotope(np.array([0.5, 0.5]), 0.5 * np.eye(2))
        sys = cora.dynamics.LinearSys(np.zeros((2, 2)), np.eye(2))
        U = cora.sets.Zonotope(np.array([0.5, 0.0]), np.zeros((0, 2)))
        R = sys.reach(initial_set=cell, input_set=U, t_final=1.0, time_step=1.0)
        chain.build_reach([R], 0, 0)
        np.testing.assert_allclose(chain.T(0)[:, 1], [0, 0.5, 0.5], atol=1e-12)
        grid = cora.plotting.plot_transitions(chain, 0, 0, R=[R])
        self.assertEqual((grid.rows, grid.cols), (1, 3))
        self.assertGreater(len(grid.tikz()), 100)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


FIELD = cora.dynamics.Partition([[0.0, 1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
