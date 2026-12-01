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
        T = cora.Trajectory(u=[[1.0], [2.0]], x=[[0.0], [0.09], [1.0]], t=[0.0, 0.3, 1.0])
        self.assertEqual((T.num_trajectories, T.num_samples, T.num_steps), (1, 1, 3))
        R = T.uniform_time_step(0.5)
        chord = 0.09 + 0.91 * 0.2 / 0.7
        np.testing.assert_allclose(np.asarray(R.x).ravel(), [0.0, chord, 1.0])
        P = cora.Trajectory(x=[[0.0], [1.0], [4.0]], t=[0.0, 1.0, 2.0]).data_points()
        np.testing.assert_allclose(np.asarray(P.dx).ravel(), [1.0, 2.0])

    def test_concat_pads_with_nan(self):
        A = cora.Trajectory(x=[[0.0], [1.0], [2.0]], time_step=0.1)
        B = cora.Trajectory(x=[[5.0], [6.0]], time_step=0.1)
        x = np.asarray(cora.Trajectory.concat([A, B]).x)
        self.assertTrue(np.isnan(x[1, 0, 2, 0]))

    def test_wrong_formats_raise(self):
        with self.assertRaises(cora.CORAError):
            cora.Trajectory(u=[[1.0], [2.0], [3.0], [4.0]], x=[[0.0], [1.0]])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
