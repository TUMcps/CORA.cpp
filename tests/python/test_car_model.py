"""test_car_model - the automaton of a car and the Markov chains that abstract it

  HAND       the cells, the columns of a small chain, a copied column of a road
  PROPERTY   the cells that the runs reach are covered by the reachable sets
  ERROR      guards out of order, a grid of one point
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/initCar.m
# CORA: discrDynamics/ProbOccupancyPrediction/initBicycle.m
# CORA: discrDynamics/ProbOccupancyPrediction/carReach.m
# CORA: discrDynamics/ProbOccupancyPrediction/carReach_reach.m
# CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m
# CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m
# CORA: discrDynamics/@markovchain/build4road.m
# CORA: discrDynamics/@markovchain/build4road_reach.m
# CORA: discrDynamics/@markovchain/private/priv_roadTransitionCopying.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def small():
    p = cora.dynamics.CarParameters()
    p.position_segments, p.velocity_segments, p.input_segments = 4, 4, 2
    return p


class CarModel(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_chains(self):
        model = cora.dynamics.init_car(small())
        self.assertEqual((model.states.nr_of_cells(), model.inputs.nr_of_cells()), (16, 2))
        bicycle = cora.dynamics.init_car(cora.dynamics.CarParameters.bicycle())
        self.assertEqual(bicycle.parameters.limit_speed, 19.0)
        runs = cora.dynamics.car_reach(model)
        sets = cora.dynamics.start_car_reach_reach(small())
        for u in range(2):
            np.testing.assert_allclose(runs.T(u).sum(axis=0), 1)
            self.assertTrue(np.all(sets.chain.T(u)[runs.T(u) > 0.03] > 0))
        self.assertEqual(cora.dynamics.start_car_reach(small()).interaction.shape[0], 34)
        coarse = cora.dynamics.car_reach_reach(model, time_step=0.1)
        np.testing.assert_allclose(coarse.T(0).sum(axis=0), 1, atol=1e-6)

    # three positions of one velocity
    def test_road_columns(self):
        field = cora.dynamics.Partition(np.array([[0.0, 3.0], [0.0, 1.0]]), [3, 1])
        chain = cora.dynamics.MarkovChain(field)
        chain.build4road([[1.5, 0.5]], [[0.5, 0.5]], 0, 0)
        np.testing.assert_allclose(chain.T(0)[:, 1:].argmax(axis=0), [2, 3, 0])
        box = cora.sets.Zonotope(np.array([1.5, 0.5]), np.diag([0.4, 0.4]))
        rest = cora.dynamics.LinearSys(np.zeros((2, 2)))
        R = rest.reach(initial_set=box, t_final=1.0, time_step=0.5)
        chain.build4road_reach([R], 1, 0)
        np.testing.assert_allclose(chain.T(1)[:, 1:].argmax(axis=0), [2, 3, 0])

    def test_errors(self):
        p = small()
        p.change_speed = 25.0
        with self.assertRaises(ValueError):
            cora.dynamics.init_car(p)
        with self.assertRaises(ValueError):
            cora.dynamics.car_reach(cora.dynamics.init_car(small()), points=1)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
