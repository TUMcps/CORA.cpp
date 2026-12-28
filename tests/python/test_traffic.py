"""test_traffic - the modes of vehicles on a road over a Markov chain

  HAND       limits by profiles and by another vehicle, a crossing, a lane change
  PROPERTY   nothing is lost between the probabilities, random chains
  ERROR      a profile and a line that are refused
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowing.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowingOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestriction.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestrictionOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossing.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossingOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChanging.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangingOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbability.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbabilityOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeEvolution.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivation.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivationOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m
# CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimizedPosOnly.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def chain(rng, m=6):
    """A chain of 10 x 2 cells with random shares that move on."""
    field = cora.dynamics.Partition(np.array([[0.0, 100.0], [0.0, 20.0]]), [10, 2])
    matrices = []
    for _ in range(m):
        a = rng.uniform(0.1, 0.9)
        T = np.eye(21) * (1 - a) + np.eye(21, k=-1) * a
        T[:, 0], T[:, -1] = 0, 0
        T[0, 0], T[-1, -1] = 1, 1
        matrices.append(T)
    return cora.dynamics.MarkovChain(field, matrices, matrices)


class Traffic(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_modes(self):
        rng = np.random.default_rng(41)
        c = chain(rng)
        inputs = cora.dynamics.Partition(np.array([[-1.0, 1.0]]), [6])
        curve = cora.dynamics.curve_profile(16, 9.5, 60, 75)
        L = cora.dynamics.speed_restriction(c.field, inputs, 0.5, curve)
        self.assertEqual(L.shape, (21, 6))
        own = cora.dynamics.speed_restriction(c.field, inputs, 0.5, lambda s, a: 1e3)
        # the outside takes only the lowest input
        np.testing.assert_allclose(own[1:], 1)
        np.testing.assert_allclose(cora.dynamics.brake_profile(12)(10, 5), np.sqrt(44))
        self.assertEqual(cora.dynamics.constant_profile(3)(0, 0), 3)
        # another vehicle: its limits, then the crossing and the lane change with it
        theta = rng.uniform(0.01, 1.0, (126, 126)) / 126
        other = [np.full((21, 6), 1 / 126)] * 3
        limits = cora.dynamics.interaction_limits(theta, other, 3)
        np.testing.assert_allclose(limits[1].ravel(), theta @ other[1].ravel())
        # nothing is lost: all start in one cell with the inputs alike
        start = np.zeros(21)
        start[1] = 1
        uniform = np.full(6, 1 / 6)
        # a crossing and a lane change keep it
        P = cora.dynamics.road_crossing(c, theta, start, uniform, 3, segment=7,
                                   probability=[0.3, 0.2, 0.1], other=other)
        np.testing.assert_allclose(P.time_point[-1].sum(), 1)
        C = cora.dynamics.lane_change(c, theta, start, uniform, 3, left=other, right=other,
                                 behind=other)
        total = C.left.time_point[-1].sum() + C.right.time_point[-1].sum()
        np.testing.assert_allclose(total, 1)
        np.testing.assert_allclose(C.stage.sum(axis=1), 1)
        self.assertEqual(len(C.probability), 3)

    def test_errors(self):
        with self.assertRaises(ValueError):
            cora.dynamics.constant_profile(0)
        c = chain(np.random.default_rng(1))
        start = np.zeros(21)
        start[1] = 1
        with self.assertRaises(ValueError):
            cora.dynamics.road_crossing(c, np.eye(126), start, np.full(6, 1 / 6), 1, segment=10,
                                   probability=[0.1])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
