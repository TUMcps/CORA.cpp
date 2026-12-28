"""test_road - roads, their geometry, overlap of vehicles and plots (cora.dynamics.Road)
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/@road/road.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/createPath.m
# CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForPath.m
# CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForManeuver.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/segData.m
# CORA: discrDynamics/ProbOccupancyPrediction/segmentData.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/segCenter.m
# CORA: discrDynamics/ProbOccupancyPrediction/segmentCenter.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/segPolytope.m
# CORA: discrDynamics/ProbOccupancyPrediction/getPolytopeForSegment.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/display.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection_database.m
# CORA: discrDynamics/ProbOccupancyPrediction/intersection/intersectionDatabase.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/deviationProbability.m
# CORA: discrDynamics/ProbOccupancyPrediction/vehicleBodyDistribution.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plot.m
# CORA: discrDynamics/ProbOccupancyPrediction/plotPositionDistribution.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plotPath.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plot3Lanes.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plotCrossing.m
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plotVehSeg.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import Road, intersection_database
from cora.plotting import (
    plot_crossing,
    plot_lanes,
    plot_path,
    plot_road,
    plot_vehicle,
)
from cora.sets import Zonotope


def coarse():
    """The coarse database of the MATLAB reference."""
    return intersection_database(deviation_segments=3, nr_of_x_segments=5, nr_of_y_segments=4,
                                 nr_of_angle_segments=6)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.R = Road(4.0, 5.0, 8).create_path([np.pi / 2, 0.0, 0.0], [0.0, 0.1], [4, 3])

    def test_path_and_centers(self):
        self.assertEqual(self.R.nr_of_segments, 8)
        np.testing.assert_allclose(self.R.segment_centers([1, 2]), [[0, 7.5], [0, 12.5]], atol=1e-12)
        center, angle = self.R.segment_pose(0, 0)
        np.testing.assert_allclose(center, [-1.75, 2.5], atol=1e-12)
        self.assertAlmostEqual(angle, np.pi / 2)
        self.assertEqual(self.R.segment_centers([0], [0, 7]).shape, (2, 2))
        self.assertEqual(self.R.segment_polytope(1, 2).dim, 2)
        self.assertIn("8 segments", self.R.display())
        # the same road from its points
        same = Road(4.0, 5.0, 8, self.R.points, self.R.angles)
        np.testing.assert_allclose(same.points, self.R.points)
        with self.assertRaises(cora.CORAError):
            self.R.segment_centers([7])

    def test_maneuver(self):
        x = np.arange(0.0, 45.0, 5.0)
        R = Road(4.0, 5.0, 8).create_path_along(x, [0, 0, .5, 1, 2, 2.5, 3, 3, 3])
        np.testing.assert_allclose(R.points[4], [19.9, 1.98], atol=1e-9)

    def test_overlap(self):
        D = coarse()
        self.assertAlmostEqual(D.x_step, 1.5298413863223275)
        self.assertEqual(D.car.shape, (6, 5, 4))
        p1 = [0.2, 0.5, 0.3, 0, 0, 0, 0, 0]
        p2 = [0, 0.6, 0.3, 0.1, 0, 0, 0, 0]
        dev = [0.05, 0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.05]
        p = self.R.intersection_probability(self.R, p1, p2, dev, dev, D)
        self.assertAlmostEqual(p, 0.49198124999999954, places=12)
        self.assertGreater(D.probability([0, 0], 0.0, [1, 0], 0.0), 0.5)

    def test_random_overlap(self):
        """The sum over all pairs of places, without a filter."""
        D = coarse()
        rng = np.random.default_rng(1)
        for _ in range(3):
            R = Road(3.0, 3.0, 3).create_path([rng.uniform(-3, 3), 0.0, 0.0], [0.2], [3])
            p, d = rng.random(4), rng.random(3)
            total = sum(D.probability(*R.segment_pose(i, k), *R.segment_pose(j, m))
                        * p[i] * d[k] * p[j] * d[m]
                        for i in range(4) for k in range(3) for j in range(4) for m in range(3))
            self.assertAlmostEqual(R.intersection_probability(R, p, p, d, d, D), total, places=9)

    def test_deviations(self):
        lane = np.zeros((1, 11))
        lane[0, 2:4] = 0.5
        q = self.R.deviation_probability(lane)
        np.testing.assert_allclose(q.left[0, 2:8], [0.03, 0.16, 0.29666666666666669,
                                                    0.30333333333333334, 0.17333333333333334,
                                                    0.03666666666666666], atol=1e-12)
        steady = self.R.deviation_probability(2)
        # constant driving has one lane only
        self.assertEqual(steady.displayed_left.shape, (2, 7))
        self.assertIsNone(steady.right)


class Plots(unittest.TestCase):
    def test_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        R = Road(2.0, 3.0, 2).create_path([0.0, 0.0, 0.0], [0.0], [3])
        ax = plt.figure().add_subplot()
        plot_road(R, [0.5, 0.0, 0.5, 0.0], [0.25, 0.75], ax=ax)
        plot_path(R, ax=ax)
        plot_lanes(R, 2, ax=ax)
        plot_crossing(R, 1, 2, ax=ax)
        plot_vehicle(R, 1, 0, Zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, 0.5]]), ax=ax)
        self.assertGreater(len(ax.patches) + len(ax.lines) + len(ax.collections), 5)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
