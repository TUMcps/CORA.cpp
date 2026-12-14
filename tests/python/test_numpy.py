"""test_numpy - the Python package on numpy and Eigen alone; every test runs without torch.
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-September-2026
# Last update:   30-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class NumpyOnly(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_a_tensor_on_eigen_is_numpy(self):
        self.assertEqual(cora.current_backend(), "eigen")
        self.assertIsInstance(cora.Tensor([1.0, 2.0]), np.ndarray)

    def test_a_torch_backend_is_refused_or_works(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(cora.errors.Install, "torch is not installed"):
                with cora.backend("torch"):
                    pass

    def test_zonotope_and_interval_take_and_give_numpy(self):
        Z = cora.sets.Zonotope(np.array([1.0, 2.0]), np.array([[0.5, 0.0], [0.0, 0.25]]))
        self.assertIsInstance(Z.center, np.ndarray)
        np.testing.assert_allclose(Z.interval().inf, [0.5, 1.75])
        np.testing.assert_allclose(Z.support_function(np.array([1.0, 1.0])), 3.75)
        M = np.array([[0.0, 1.0], [-1.0, 0.0]])
        np.testing.assert_allclose((M @ Z).center, [2.0, -1.0])
        np.testing.assert_allclose((Z + np.array([1.0, 1.0])).center, [2.0, 3.0])
        I = cora.sets.Interval(np.array([-1.0, 0.0]), np.array([1.0, 2.0]))
        np.testing.assert_allclose(I.half_width, [1.0, 1.0])
        self.assertTrue(np.all(I.contains(np.array([0.0, 1.0]))))

    def test_linear_reach_and_simulate(self):
        sys = cora.dynamics.LinearSys(np.array([[-0.5, 1.0], [-1.0, -0.5]]))
        X0 = cora.sets.Zonotope(np.array([1.0, 0.0]), 0.1 * np.eye(2))
        R = sys.reach(X0, time_step=0.1, t_final=1.0)
        x = np.asarray(sys.simulate(np.array([[1.0, 0.0]]), time_step=0.1, t_final=1.0).points())
        # the reachable sets contain the simulations
        self.assertEqual(x.shape, (11, 1, 2))
        for k, Z in enumerate(R.time_point):
            box = Z.interval()
            self.assertTrue(np.all(box.inf <= x[k, 0] + 1e-9))
            self.assertTrue(np.all(x[k, 0] <= box.sup + 1e-9))

    # the nonlinear system on numpy arrays
    def test_nonlinear_reach(self):
        sys = cora.dynamics.NonlinearSys(lambda x: [x[1], -x[0]], 2)
        X0 = cora.sets.Zonotope(np.array([1.0, 0.0]), 0.05 * np.eye(2))
        self.assertEqual(len(sys.reach(X0, time_step=0.05, t_final=0.5).time_interval), 10)
        self.assertEqual(sys.simulate(np.array([[1.0, 0.0]]), time_step=0.05, t_final=0.5).num_steps, 11)

    def test_neural_network_and_specification(self):
        W, b = np.array([[1.0, -1.0], [0.5, 2.0]]), np.array([0.1, -0.2])
        net = cora.nn.NeuralNetwork([(W, b)])
        x = np.array([0.3, 0.4])
        np.testing.assert_allclose(net.evaluate(x), W @ x + b)
        Y = net.evaluate(cora.sets.Zonotope(x, 0.1 * np.eye(2)))
        spec = cora.specification.Specification.safe_set(
            cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([10.0]))
        )
        self.assertTrue(spec.check(Y))

    def test_rng_draws_the_library_stream(self):
        # the numbers of the C++ Rng: repeatable, in range, a stream that moves on
        a = cora.Rng(3).uniform(6, 2.0, 4.0)
        np.testing.assert_array_equal(a, cora.Rng(3).uniform(6, 2.0, 4.0))
        self.assertTrue(np.all((2.0 <= a) & (a < 4.0)))
        rng = cora.Rng(3)
        np.testing.assert_array_equal(rng.uniform(6, 2.0, 4.0), a)
        self.assertFalse(np.array_equal(rng.uniform(6, 2.0, 4.0), a))
        n = cora.Rng(5).normal(1000, 2.0)
        np.testing.assert_array_equal(n, cora.Rng(5).normal(1000, 2.0))
        self.assertLess(abs(np.std(n) - 2.0), 0.2)

    def test_plot_takes_numpy_points(self):
        # plotting arrays
        import matplotlib
        matplotlib.use("Agg")
        cora.plotting.plot(np.array([[0.0, 1.0], [0.0, 1.0]]), dims=[0, 1])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
