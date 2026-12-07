"""test_trajectory - Trajectory in Python: ranks, resampling, data points and concat.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Laura Luetzow, Niklas Kochdumper
# CORA: global/classes/@trajectory/trajectory.m
# CORA: global/classes/@trajectory/uniformTimeStepSize.m
# CORA: global/classes/@trajectory/getDataPoints.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Trajectories(unittest.TestCase):
    def test_resampling_and_points(self):
        T = cora.dynamics.Trajectory(u=[[1.0], [2.0]], x=[[0.0], [0.09], [1.0]], t=[0.0, 0.3, 1.0])
        self.assertEqual((T.num_trajectories, T.num_samples, T.num_steps), (1, 1, 3))
        R = T.uniform_time_step(0.5)
        chord = 0.09 + 0.91 * 0.2 / 0.7
        np.testing.assert_allclose(np.asarray(R.x).ravel(), [0.0, chord, 1.0])
        P = cora.dynamics.Trajectory(x=[[0.0], [1.0], [4.0]], t=[0.0, 1.0, 2.0]).data_points()
        np.testing.assert_allclose(np.asarray(P.dx).ravel(), [1.0, 2.0])

    def test_concat_pads_with_nan(self):
        A = cora.dynamics.Trajectory(x=[[0.0], [1.0], [2.0]], time_step=0.1)
        B = cora.dynamics.Trajectory(x=[[5.0], [6.0]], time_step=0.1)
        x = np.asarray(cora.dynamics.Trajectory.concat([A, B]).x)
        self.assertTrue(np.isnan(x[1, 0, 2, 0]))

    def test_points_per_time_point(self):
        # from_points takes the points of every time point; points_at and points give them back
        x = [np.array([[0.0, 1.0], [2.0, 3.0]]) + k for k in range(3)]
        T = cora.dynamics.Trajectory.from_points(x, time_step=0.5)
        self.assertEqual((T.num_trajectories, T.num_steps), (2, 3))
        np.testing.assert_allclose(np.asarray(T.points_at(1)), x[1])
        np.testing.assert_allclose(np.asarray(T.points()), np.asarray(x))
        self.assertIsNone(T.locations)
        L = T.with_locations(np.zeros((2, 3)))
        np.testing.assert_array_equal(np.asarray(L.locations), np.zeros((2, 3)))
        y = cora.dynamics.Trajectory.from_points(x, time_step=0.5, y=[v[:, :1] for v in x])
        np.testing.assert_allclose(np.asarray(y.points_at(2, outputs=True)), x[2][:, :1])

    def test_wrong_formats_raise(self):
        with self.assertRaises(cora.CORAError):
            cora.dynamics.Trajectory(u=[[1.0], [2.0], [3.0], [4.0]], x=[[0.0], [1.0]])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
