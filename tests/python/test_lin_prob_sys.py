"""test_lin_prob_sys - linear systems driven by white noise in Python

  HAND       the matrices, the covariance of the noise, the laws at the steps
  PROPERTY   random runs lie in the confidence sets for a large gamma
  ERROR      a matrix that is not square, an input set of another dimension
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@linProbSys/linProbSys.m
# CORA: contDynamics/@linProbSys/display.m
# CORA: contDynamics/@linProbSys/getPrintSystemInfo.m
# CORA: contDynamics/@linProbSys/getfcn.m
# CORA: contDynamics/@linProbSys/initReach.m
# CORA: contDynamics/@linProbSys/plot.m
# CORA: contDynamics/@linProbSys/post.m
# CORA: contDynamics/@linProbSys/simulate.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class LinProbSys(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_the_matrices_and_the_noise(self):
        sys = spiral()
        self.assertEqual((sys.dim, sys.input_dim), (2, 1))
        np.testing.assert_allclose(sys.linear_sys().A, sys.A)
        self.assertEqual((sys.B.shape, sys.C.shape), ((2, 1), (2, 2)))
        self.assertIn("2 states", str(sys))
        # x' = x + w: (e^2 - 1) / 2
        one = cora.dynamics.LinProbSys(np.array([[1.0]]))
        np.testing.assert_allclose(one.noise_covariance(1.0), [[(np.exp(2) - 1) / 2]])
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.dynamics.LinProbSys(np.array([[1.0, 2.0]]))

    def test_the_laws_of_the_steps(self):
        sys = spiral()
        R = sys.reach(initial_set=X0, input_set=U, t_final=0.2, time_step=0.1)
        self.assertEqual((len(R.time_interval), len(R.time_point)), (2, 3))
        first = sys.init_reach(X0, U, time_step=0.1)
        second = sys.post(first, U, time_step=0.1)
        np.testing.assert_array_equal(second.time_point.sigma, R.time_point[2].sigma)
        self.assertEqual(second.time_interval.gamma, 6.0)
        with self.assertRaises(cora.errors.DimensionMismatch):
            sys.reach(initial_set=X0, input_set=X0.mean, t_final=0.2, time_step=0.1)

    def test_simulate(self):
        # the ends of random runs are within six standard deviations
        sys = spiral()
        R = sys.reach(initial_set=X0, input_set=U, t_final=0.5, time_step=0.05)
        T = sys.simulate_random(initial_set=X0, input_set=U, t_final=0.5, num_samples=50,
                                time_step=0.1)
        box = R.time_point[-1].interval()
        ends = np.asarray(T.x)[:, 0, -1]
        self.assertTrue(np.all(ends <= box.sup) and np.all(ends >= box.inf))
        # the density of the laws, a shade per level
        self.assertGreater(len(plot_density(R).tikz()), 100)
        S = sys.simulate(initial_state=np.array([[1.0, 0.0]]), input=np.array([0.1]), t_final=1.0,
                         time_step=0.25)
        self.assertEqual(np.asarray(S.x).shape, (1, 1, 5, 2))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def plot_density(R):
    """The figure with the density of the laws."""
    fig = cora._cora.Figure()
    fig.plot_density(R, [0, 1], 2.5)
    return fig


def spiral():
    """A spiral with one input and noise on both states."""
    return cora.dynamics.LinProbSys(np.array([[-1.0, -4.0], [4.0, -1.0]]), np.array([[1.0], [0.0]]),
                                    0.7 * np.eye(2))


X0 = cora.sets.ProbZonotope(cora.sets.Zonotope(np.array([3.0, 3.0]), 0.1 * np.eye(2)),
                            0.3 * np.eye(2), 6.0)

U = cora.sets.Zonotope(np.array([0.0]), np.array([[0.1]]))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
