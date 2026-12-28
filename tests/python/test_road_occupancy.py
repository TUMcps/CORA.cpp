"""test_road_occupancy - crash probabilities, interaction and rectangles (cora.dynamics)
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/calculateCrashProbability.m
# CORA: discrDynamics/ProbOccupancyPrediction/Car.m
# CORA: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m
# CORA: discrDynamics/ProbOccupancyPrediction/intersection/rot2d.m
# CORA: discrDynamics/ProbOccupancyPrediction/interaction/crashCheck.m
# CORA: discrDynamics/ProbOccupancyPrediction/interaction/interaction.m
# CORA: discrDynamics/ProbOccupancyPrediction/interaction/convertInteractionMatrix.m
# CORA: discrDynamics/ProbOccupancyPrediction/plotHisto.m
# CORA: discrDynamics/ProbOccupancyPrediction/plotHistobars.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import (
    Car,
    Partition,
    Rectangle,
    Road,
    convert_interaction_matrix,
    crash_check,
    crash_probability,
    interaction,
    intersection_database,
    rot2d,
)
from cora.plotting import plot_histogram, plot_histogram_bars


class Occupancy(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_rectangles(self):
        a = Rectangle(4.0, 2.0)
        self.assertTrue(a.is_intersecting(Rectangle(4.0, 2.0, 0.0, [4.0, 0.0])))
        # touching rectangles meet, a gap of 1 mm separates
        self.assertFalse(a.is_intersecting(Rectangle(4.0, 2.0, 0.0, [4.001, 0.0])))
        self.assertAlmostEqual(a.radius(), np.sqrt(5.0))
        np.testing.assert_allclose(a.vertices()[0], [2, 1])
        np.testing.assert_allclose(rot2d(np.pi / 2, [[1.0], [0.0]]), [[0], [1]], atol=1e-12)

    def test_crash_check(self):
        self.assertTrue(crash_check([0.0, 10.0], [1.0, 0.0], 0.0, 0.0, 1.0))
        self.assertFalse(crash_check([0.0, 0.0], [1.0, 0.0], 1.0, 0.0, 1.0))

    def test_interaction(self):
        states = Partition([[0.0, 10.0, 20.0, 30.0, 40.0], [0.0, 4.0, 8.0]])
        # the matrix of MATLAB, and the blocks by their indices
        theta = interaction(states, Partition([[-1.0, 0.0, 1.0]]), 0.5)
        self.assertEqual(theta.shape, (18, 18))
        self.assertAlmostEqual(float(theta.sum()), 175.00989999999999, places=9)
        rng = np.random.default_rng(2)
        blocks = rng.random((2, 3, 3, 2))
        m = convert_interaction_matrix(blocks)
        self.assertEqual(m.shape, (6, 6))
        self.assertEqual(m[2 * 2 + 1, 1 * 3 + 2], blocks[1, 2, 2, 1])

    # a car of one step is held for all
    def test_crash_probability(self):
        D = intersection_database(deviation_segments=3, nr_of_x_segments=5, nr_of_y_segments=4,
                                  nr_of_angle_segments=6)
        R = Road(4.0, 5.0, 3).create_path([0.0, 0.0, 0.0], [0.0], [3])
        rng = np.random.default_rng(3)
        p, d = rng.random((2, 4)), rng.random(3)
        q = crash_probability(Car(R, p, d), Car(R, p[0], d), D)
        self.assertEqual(q.shape, (2,))
        self.assertAlmostEqual(q[1], R.intersection_probability(R, p[1], p[0], d, d, D))

    # steps and bars of random probabilities
    def test_histograms(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C = Partition([[0.0, 1.0, 3.0]])
        rng = np.random.default_rng(4)
        ax = plt.figure().add_subplot()
        for _ in range(3):
            p = rng.random(2)
            plot_histogram(C, p, ax=ax)
            plot_histogram_bars(C, p, ax=ax)
        self.assertGreater(len(ax.patches) + len(ax.lines) + len(ax.collections), 2)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
