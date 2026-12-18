"""test_simulate_random_samplings - the samplings standard, gaussian and rrt of simulate_random.
"""

# Authors:       Claude Opus 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# PROPERTY: contDynamics/@contDynamics/private/priv_simulateStandard.m
# PROPERTY: contDynamics/@contDynamics/private/priv_simulateGaussian.m
# PROPERTY: contDynamics/@contDynamics/private/priv_simulateRRT.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


# the sets and the systems of the cases
X0 = cora.sets.Zonotope([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
U = cora.sets.Zonotope([0.2, 0.0], [[0.1, 0.0], [0.0, 0.1]])
A = np.array([[-0.2, 1.0], [-1.0, -0.2]])


def rotation():
    return cora.dynamics.LinearSys(A, np.eye(2))


def pendulum():
    return cora.dynamics.NonlinearSys(
        lambda x, u: [x[1] + u[0], -cora.tensor.sin(x[0]) - 0.3 * x[1] + u[1]], 2, 2)


def in_reach(R, run, step):
    # every run lies at every step in the time-point set of that step
    for k in range(run.num_steps):
        j = int(round(float(run.t[k]) / step))
        if not R.time_point[j].contains(np.asarray(run.points_at(k)), tol=1e-9).all():
            return False
    return True


class Samplings(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_standard_starts_at_corners_first(self):
        # the first half of the start points are corners of the box
        alg = cora.dynamics.alg.RandomStandard(time_step=0.1, frac_vert=0.5)
        run = rotation().simulate_random(X0, alg=alg, num_samples=10, t_final=1.0, input_set=U,
                                         rng=cora.Rng(11))
        x0 = np.asarray(run.points_at(0))
        np.testing.assert_allclose(np.abs(x0[:5] - [1.0, 0.0]), 1.0, atol=1e-12)
        self.assertTrue(X0.contains(x0, tol=1e-9).all())
        self.assertEqual(run.num_steps, 11)

    def test_standard_inputs_are_piecewise_constant(self):
        integrator = cora.dynamics.LinearSys(np.zeros((2, 2)), np.eye(2))
        point = cora.sets.Zonotope([0.0, 0.0], [[0.0, 0.0]])
        run = integrator.simulate_random(point, alg="standard", time_step=0.125, frac_inp_vert=0.5,
                                         nr_const_inp=4, num_samples=6, t_final=1.0, input_set=U,
                                         rng=cora.Rng(12))
        p = [np.asarray(run.points_at(k)) for k in range(run.num_steps)]
        for piece in range(4):
            u1, u2 = (p[2 * piece + 1] - p[2 * piece]) * 8, (p[2 * piece + 2] - p[2 * piece + 1]) * 8
            np.testing.assert_allclose(u1, u2, atol=1e-9)
            self.assertTrue(U.contains(u1, tol=1e-9).all())
            np.testing.assert_allclose(np.abs(u1[:3] - [0.2, 0.0]), 0.1, atol=1e-9)

    def test_runs_lie_in_the_reachable_set(self):
        # each sampling of the linear system, then of the nonlinear one
        R = rotation().reach(X0, time_step=0.1, t_final=1.0, input_set=U)
        algs = cora.dynamics.alg
        for alg in (algs.RandomStandard(time_step=0.1, frac_vert=0.3), algs.RandomGaussian(time_step=0.1),
                    algs.RandomRrt(reach_step=0.1)):
            run = rotation().simulate_random(X0, alg=alg, num_samples=20, t_final=1.0, input_set=U,
                                             rng=cora.Rng(21))
            self.assertTrue(in_reach(R, run, 0.1), alg)
        # the pendulum: each sampling, rrt with the steps of the reachable set
        x0 = cora.sets.Zonotope([0.5, 0.0], [[0.05, 0.0], [0.0, 0.05]])
        u = cora.sets.Zonotope([0.0, 0.0], [[0.02, 0.0], [0.0, 0.02]])
        R = pendulum().reach(x0, time_step=0.05, t_final=0.5, input_set=u)
        for alg in ("standard", "gaussian"):
            run = pendulum().simulate_random(x0, alg=alg, time_step=0.05, num_samples=10,
                                             t_final=0.5, input_set=u, rng=cora.Rng(22))
            self.assertTrue(in_reach(R, run, 0.05), alg)
        run = pendulum().simulate_random(x0, alg="rrt", reach_step=0.05, num_samples=10, t_final=0.5,
                                         input_set=u, rng=cora.Rng(23))
        self.assertTrue(in_reach(R, run, 0.05))

    def test_gaussian_draws_lie_in_the_set_and_repeat(self):
        E = cora.sets.Ellipsoid([1.0, 0.0], [[0.5, 0.1], [0.1, 0.2]])
        alg = cora.dynamics.alg.RandomGaussian(time_step=0.1, p_conf=0.9, nr_const_inp=2)
        # the same seed repeats the draws, which lie in the ellipsoid
        a = rotation().simulate_random(E, alg=alg, num_samples=50, t_final=0.5, input_set=U,
                                       rng=cora.Rng(31))
        b = rotation().simulate_random(E, alg=alg, num_samples=50, t_final=0.5, input_set=U,
                                       rng=cora.Rng(31))
        np.testing.assert_array_equal(np.asarray(a.points_at(5)), np.asarray(b.points_at(5)))
        self.assertTrue(E.contains(np.asarray(a.points_at(0)), tol=1e-9).all())

    def test_rrt_is_sampled_at_the_steps(self):
        # one point per step of the reachable set, the roots at corners
        box = cora.sets.Interval([0.0, -1.0], [2.0, 1.0])
        alg = cora.dynamics.alg.RandomRrt(reach_step=0.1, stretch_fac=1.2)
        run = rotation().simulate_random(box, alg=alg, num_samples=8, t_final=0.5, input_set=U,
                                         rng=cora.Rng(41))
        self.assertEqual(run.num_steps, 6)
        np.testing.assert_allclose(np.abs(np.asarray(run.points_at(0)) - [1.0, 0.0]), 1.0, atol=1e-12)

    def test_refusals(self):
        with self.assertRaises(cora.errors.CORAError):
            rotation().simulate_random(X0, alg=cora.dynamics.alg.RandomStandard(frac_vert=2.0), num_samples=4,
                                       t_final=0.5, input_set=U)
        with self.assertRaises(cora.errors.CORAError):
            rotation().simulate_random(X0, alg="rrt", num_samples=4, t_final=0.5, input_set=U)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
