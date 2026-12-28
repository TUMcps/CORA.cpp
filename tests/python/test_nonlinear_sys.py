"""test_nonlinear_sys - NonlinearSys, Expr and Zonotope.reduce in Python.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   10-December-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
# CORA: contDynamics/@contDynamics/derivatives.m
# CORA: contDynamics/@contDynamics/linReach.m
# CORA: contDynamics/@contDynamics/reach.m
# CORA: contDynamics/@contDynamics/simulateRandom.m
# CORA: contDynamics/@nonlinearSys/initReach.m
# CORA: contDynamics/@nonlinearSys/initReach_adaptive.m
# CORA: contDynamics/@nonlinearSys/linReach_adaptive.m
# CORA: contDynamics/@nonlinearSys/linearize.m
# CORA: contDynamics/@nonlinearSys/nonlinearSys.m
# CORA: contDynamics/@nonlinearSys/reach_adaptive.m
# CORA: contDynamics/@nonlinearSys/post.m
# CORA: contDynamics/@nonlinearSys/simulate.m
# CORA: contSet/@zonotope/generateRandom.m
# CORA: contSet/@zonotope/reduce.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import numpy as np


try:
    import torch
except ImportError:  # numpy-only build: test_numpy.py covers it
    raise unittest.SkipTest("needs torch") from None

import cora


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


class Expressions(unittest.TestCase):
    # the operators
    def test_python_operators_build_expressions(self):
        x = cora.tensor.Expr.var(0)
        e = 2 * x - 1 / (x + 3) + x ** 2 + cora.tensor.sin(x) * cora.tensor.cos(x) - cora.tensor.exp(-x)
        v = 0.7
        expected = 2 * v - 1 / (v + 3) + v ** 2 + np.sin(v) * np.cos(v) - np.exp(-v)
        self.assertAlmostEqual(e.eval([v]), expected, places=12)

    def test_the_derivative_is_symbolic(self):
        x = cora.tensor.Expr.var(0)
        self.assertAlmostEqual((x ** 3).diff(0).eval([2.0]), 12.0, places=12)
        self.assertAlmostEqual(cora.tensor.sin(x).diff(0).eval([0.0]), 1.0, places=12)

    def test_dynamics_may_return_numbers(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [x[1], 0.0], 2)
        x = sys.simulate(cora.Tensor([[0.0, 1.0]]), time_step=0.1, t_final=1.0).points()
        self.assertAlmostEqual(float(x[-1][0, 0]), 1.0, places=9)

    def test_wrong_dynamics_are_described(self):
        with self.assertRaises(ValueError) as caught:
            cora.dynamics.NonlinearSys(lambda x: [x[0]], 2)
        self.assertIn("1 components for a system of dimension 2", str(caught.exception))


class Simulate(unittest.TestCase):
    # dense output
    def test_dense_output_without_a_time_step(self):
        sys = van_der_pol()
        x0 = cora.Tensor([[1.4, 2.3]])
        # without a time_step: every integration step (1e-3), ending at t_final
        dense = sys.simulate(x0, t_final=1.0)
        sampled = sys.simulate(x0, time_step=0.1, t_final=1.0)
        # more points than sampled, with increasing times
        self.assertGreater(dense.num_steps, sampled.num_steps)
        self.assertEqual((dense.num_steps, sampled.num_steps), (1001, 11))
        self.assertAlmostEqual(float(dense.t[-1]), 1.0, places=12)
        self.assertTrue(np.all(np.diff(np.asarray(dense.t)) > 0))
        # the sampled points are the dense ones at the sampling times
        for k in range(11):
            np.testing.assert_allclose(np.asarray(sampled.points_at(k)), np.asarray(dense.points_at(100 * k)),
                                       atol=1e-9)
        # simulate_random is dense unless it gets a time_step
        self.assertEqual(van_der_pol().simulate_random(start(), num_samples=2, t_final=0.5).num_steps, 501)
        self.assertEqual(
            van_der_pol().simulate_random(start(), num_samples=2, time_step=0.1, t_final=0.5).num_steps, 6)

    # the harmonic oscillator
    def test_follows_the_harmonic_oscillator(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [x[1], -x[0]], 2)
        x = np.asarray(sys.simulate(cora.Tensor([[1.0, 0.0]]), time_step=0.1, t_final=2.0).points())
        self.assertEqual(tuple(x.shape), (21, 1, 2))
        np.testing.assert_allclose(np.asarray(x[-1]).ravel(), [np.cos(2.0), -np.sin(2.0)], atol=1e-9)

    def test_numpy_agrees_with_torch(self):
        x0 = np.array([[1.4, 2.3]])
        on_eigen = van_der_pol().simulate(x0, time_step=0.05, t_final=1.0).points()
        on_torch = van_der_pol().simulate(torch.tensor(x0), time_step=0.05, t_final=1.0).points()
        self.assertIsInstance(on_eigen[0], np.ndarray)
        np.testing.assert_allclose(np.asarray(on_eigen), torch.stack(on_torch).numpy(), atol=1e-12)

    def test_random_points_are_repeatable(self):
        a = np.asarray(van_der_pol().simulate_random(start(), num_samples=4, time_step=0.05, t_final=0.5,
                                                     rng=cora.Rng(2)).points())
        b = np.asarray(van_der_pol().simulate_random(start(), num_samples=4, time_step=0.05, t_final=0.5,
                                                     rng=cora.Rng(2)).points())
        self.assertEqual(tuple(a.shape), (11, 4, 2))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class ReachSet(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("torch"))  # torch is never the default

    def test_simulations_stay_in_the_enclosures(self):
        R = van_der_pol().reach(start(), time_step=0.005, t_final=1.0)
        # random simulations stay in the reachable sets
        run = van_der_pol().simulate_random(
            start(), num_samples=20, time_step=0.005, t_final=1.0, rng=cora.Rng(3)
        )
        x = np.asarray(torch.stack(run.points()))
        self.assertEqual(len(R.time_point), len(R.time_interval) + 1)
        for k, Z in enumerate(R.time_point):
            box = Z.interval()
            self.assertTrue(np.all(x[k] >= np.asarray(box.inf) - 1e-9))
            self.assertTrue(np.all(x[k] <= np.asarray(box.sup) + 1e-9))

    def test_the_zonotope_order_limits_the_generators(self):
        R = van_der_pol().reach(start(), time_step=0.01, t_final=0.5, zonotope_order=3)
        # CORA reduces in post: the sets of the first step keep their generators
        self.assertLessEqual(max(np.asarray(Z.generators).shape[0] for Z in R.time_point[2:]), 6)

    def test_inputs_and_the_steps(self):
        sys = cora.dynamics.NonlinearSys(
            lambda x, u: [x[1], (1 - x[0] ** 2) * x[1] - x[0] + u[0]], 2, inputs=1
        )
        U = cora.sets.Zonotope(cora.Tensor([0.0]), 0.1 * cora.Tensor.eye(1))
        lin = sys.linearize(start(), time_step=0.01, U=U)
        self.assertEqual(np.asarray(lin.x_star).shape, (2,))
        # init_reach and post are the first two steps of reach, at tensor order 3 here
        options = dict(time_step=0.01, tensor_order=3, error_order=5, intermediate_order=10)
        R = sys.reach(start(), input_set=U, t_final=0.02, **options)
        step = sys.post(sys.init_reach(start(), U, **options), U, **options)
        self.assertTrue(np.allclose(np.asarray(step.time_point.center), np.asarray(R.time_point[2].center)))

    def test_the_adaptive_algorithm_chooses_the_steps(self):
        R = van_der_pol().reach(start(), alg="linearization_adaptive", t_final=0.5)
        # one time per set boundary, from 0 to t_final, increasing
        t = np.asarray(R.time)
        self.assertEqual(len(t), len(R.time_point))
        self.assertEqual(len(R.time_point), len(R.time_interval) + 1)
        self.assertEqual(t[0], 0.0)
        self.assertGreaterEqual(t[-1], 0.5)
        self.assertTrue(np.all(np.diff(t) > 0))

    def test_a_step_that_is_too_large_is_described(self):
        with self.assertRaises(RuntimeError) as caught:
            van_der_pol().reach(start(), time_step=5.0, t_final=10.0)
        self.assertIn("too large", str(caught.exception))

    def test_reduce_encloses_the_zonotope(self):
        Z = cora.sets.Zonotope.generate_random(cora.Rng(1), 3, nr_generators=20)
        R = Z.reduce(2)
        self.assertEqual(np.asarray(R.generators).shape, (6, 3))
        for k in range(20):
            d = torch.randn(3, dtype=torch.float64, generator=torch.Generator().manual_seed(k))
            # the support functions of the reachable set
            self.assertGreaterEqual(float(R.support_function(d)), float(Z.support_function(d)) - 1e-9)

    def test_reduce_adaptive_boxes_the_small_generators(self):
        Z = cora.sets.Zonotope(cora.Tensor([1.0, 2.0]),
                          cora.Tensor([[1.0, 1.0], [0.5, -0.4], [0.3, 0.01]]))
        # the third generator is boxed: two kept and two box generators
        self.assertEqual(np.asarray(Z.reduce_adaptive(0.05).generators).shape, (4, 2))
        # everything boxed: the box of Z
        self.assertTrue(np.allclose(np.asarray(Z.reduce_adaptive(1.0).generators), [[1.8, 0.0], [0.0, 1.41]]))
        with self.assertRaises(cora.errors.WrongValue):
            Z.reduce_adaptive(-1.0)

    def test_reduce_pca_boxes_the_generators(self):
        Z = cora.sets.Zonotope(cora.Tensor([0.0, 0.0]),
                          cora.Tensor([[3.0, 0.0], [1.0, 0.0], [0.0, 2.0]]))
        # three generators in the plane become two, the box of them
        R = Z.reduce_pca()
        self.assertEqual(np.asarray(R.generators).shape, (2, 2))
        np.testing.assert_allclose(np.abs(np.asarray(R.generators)).sum(axis=1), [4.0, 2.0], atol=1e-12)
        # order 2: at most 2 n generators stay as they are
        self.assertEqual(np.asarray(Z.reduce_pca(order=2).generators).shape, (3, 2))
        with self.assertRaises(cora.errors.WrongValue):
            Z.reduce_pca(order=0)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def van_der_pol():
    return cora.dynamics.NonlinearSys(lambda x: [x[1], (1 - x[0] ** 2) * x[1] - x[0]], 2)


def start():
    return cora.sets.Zonotope(cora.Tensor([1.4, 2.3]), 0.05 * cora.Tensor.eye(2))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
