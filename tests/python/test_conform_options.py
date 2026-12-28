"""test_conform_options - the options of conform and the conformance of further systems in Python.

The bindings forward: the Frobenius cost, rotations, outliers and the recursion of conform as
keywords, with ConformResult.outliers; NonlinearSysDT general_output_model and conform; LinearARX conform
and isconform; NonlinearARX conform, whose cost for a linear model is that of LinearARX with the
centers fixed.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Laura Luetzow, Matthias Althoff
# CORA: contDynamics/@contDynamics/conform.m
# CORA: contDynamics/@contDynamics/isconform.m
# CORA: contDynamics/@contDynamics/private/priv_conform_white.m
# CORA: contDynamics/@contDynamics/private/priv_conform_iterOD.m
# CORA: contDynamics/@nonlinearSysDT/computeGO.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Options(unittest.TestCase):
    # the Frobenius cost, rotations and the recursion keep the sets conformant
    def test_costs_and_recursion(self):
        suite, sys = pedestrian_suite(np.random.default_rng(2))
        R0, U = estimate()
        plain = sys.conform(suite, R0, input_set=U, constraints="half")
        for options in ({"cost": "frob"}, {"num_rotations": 2},
                        {"recursive": "alpha", "batch_size": 1}):
            r = sys.conform(suite, R0, input_set=U, constraints="half", **options)
            self.assertTrue(r.feasible, options)
            if "recursive" not in options:
                check = sys.isconform(suite, r.sets.initial_set, input_set=r.sets.input_set,
                                      tol=1e-7)
                self.assertTrue(check.conform, options)
        rotated = sys.conform(suite, R0, input_set=U, constraints="half", num_rotations=2)
        self.assertGreater(rotated.cost, plain.cost)

    # an outlier is found and left out
    def test_outliers(self):
        suite, sys = pedestrian_suite(np.random.default_rng(2), M=5)
        R0, U = estimate()
        y = np.array(suite.y)
        y[1, :, 1:] += 3.0                                    # a jump after the first step
        far = cora.dynamics.Trajectory(u=suite.u, x=suite.x, y=y, time_step=0.01)
        for method in ("rmse", "greedy", "search"):
            r = sys.conform(far, R0, input_set=U, num_outliers=1, outlier_method=method)
            self.assertEqual(list(r.outliers), [1], method)
        self.assertEqual(list(sys.conform(far, R0, input_set=U).outliers), [])
        with self.assertRaises(cora.CORAError):
            sys.conform(far, R0, input_set=U, constraints="half", num_outliers=1,
                        outlier_method="MILP")
        # the mixed-integer program on three test cases of one realization: a few seconds
        few, sys = pedestrian_suite(np.random.default_rng(2), M=3)
        y = np.array(few.y)[:, :1]
        y[1, :, 1:] += 3.0
        one = cora.dynamics.Trajectory(u=few.u, x=few.x, y=y, time_step=0.01)
        r = sys.conform(one, R0, input_set=U, constraints="gen", num_outliers=1,
                        outlier_method="MILP")
        self.assertEqual(list(r.outliers), [1])


class OtherSystems(unittest.TestCase):
    # a nonlinear system: the general output model and conform
    def test_nonlinear_sys_dt(self):
        sys = cora.dynamics.NonlinearSysDT(
            lambda x, u: [x[0] + 0.1 * x[1], x[1] + 0.1 * (-cora.tensor.sin(x[0]) - 0.2 * x[1] + u[0])],
            2, inputs=1, time_step=0.1, g=lambda x, u: [x[0], x[0] * x[1]], outputs=2)
        G = sys.general_output_model(5, np.array([0.5, -0.3]), u=np.array([[0.3], [-0.1], [0.2], [0.0],
                                                                  [0.4]]))
        self.assertEqual(np.asarray(G.C).shape[0], 5)
# three test cases of three realizations, simulated with perturbed states and inputs
        rng = np.random.default_rng(4)
        x0, u = 0.4 * rng.uniform(-1, 1, (3, 2)), 0.3 * rng.uniform(-1, 1, (3, 5, 1))
        ys = []
        for _ in range(3):
            xs = x0 + 0.05 * rng.uniform(-1, 1, x0.shape)
            signal = [u[:, k] + 0.02 * rng.uniform(-1, 1, (3, 1)) for k in range(5)]
            run = sys.simulate(xs, 0.4, input_signal=signal, with_output=True)
            ys.append(np.asarray(run.points(outputs=True)).transpose(1, 0, 2))
# the suite and conform with the unit boxes
        suite = cora.dynamics.Trajectory(u=u, x=x0[:, None, None], y=np.stack(ys, 1), time_step=0.1)
        R0 = cora.sets.Zonotope(np.zeros(2), np.eye(2))
        U = cora.sets.Zonotope(np.zeros(1), np.eye(1))
        r = sys.conform(suite, R0, input_set=U, constraints="half")
        self.assertTrue(r.feasible)
        self.assertEqual(np.asarray(r.scaling).shape, (3,))
        self.assertGreater(r.cost, 0)

    # the ARX models: conform, isconform, and the nonlinear form of a linear model
    def test_arx(self):
        sys = cora.dynamics.LinearARX(np.array([[[-0.4, 0.6], [0.6, -0.4]], [[0.1, 0.0], [0.2, -0.5]]]),
                             np.array([[[0.0], [0.0]], [[0.3], [-0.7]], [[0.1], [0.0]]]), 0.1)
        rng = np.random.default_rng(5)
        u = 0.4 * rng.uniform(-1, 1, (1, 6, 1))
        ys = [np.asarray(sys.simulate(np.array([[[1.0, -1.0], [2.0, 0.5]]]) + 0.1 * s, 0.5,
                                      u + 0.05 * rng.uniform(-1, 1, u.shape)).y)[:, 0]
              for s in range(3)]
        suite = cora.dynamics.Trajectory(u=u, y=np.stack(ys, 1), time_step=0.1)
# the window of the first two outputs and the input
        R0 = cora.sets.Zonotope(np.zeros(4), np.eye(4))
        U = cora.sets.Zonotope(np.zeros(1), np.eye(1))
        r = sys.conform(suite, R0, input_set=U)
        self.assertTrue(r.feasible)
        self.assertTrue(sys.isconform(suite, r.sets.initial_set, input_set=r.sets.input_set,
                                      tol=1e-7).conform)
# the same model as a nonlinear one: the cost with the centers fixed
        nonlinear = cora.dynamics.NonlinearARX(
            lambda y, v: [-0.4 * y[2] + 0.6 * y[3] + 0.1 * y[0] + 0.3 * v[1] + 0.1 * v[0],
                          0.6 * y[2] - 0.4 * y[3] + 0.2 * y[0] - 0.5 * y[1] - 0.7 * v[1]],
            2, 1, 2, 0.1)
        fixed = sys.conform(suite, R0, input_set=U, cp_lim=0.0)
        self.assertAlmostEqual(nonlinear.conform(suite, R0, input_set=U).cost, fixed.cost,
                               delta=1e-9 * (1 + fixed.cost))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def pedestrian_suite(rng, M=2):
    """CORA's pedestrian model and M test cases of three realizations and four time points."""
    A = np.eye(4) + 0.01 * np.eye(4, k=2)
    B = np.array([[5e-5, 0, 0, 0], [0, 5e-5, 0, 0], [0.01, 0, 0, 0], [0, 0.01, 0, 0]])
    sys = cora.dynamics.LinearSysDT(A, 0.01, B=B, C=np.eye(2, 4), D=np.eye(2, 4, k=2))
    u = rng.normal(size=(M, 4, 4))
    x0 = 0.1 * rng.normal(size=(M, 4))
    ys = [np.asarray(sys.simulate(x0, 0.03, u=u + 0.2 * rng.uniform(-1, 1, u.shape)).y)[:, 0]
          for _ in range(3)]
    return cora.dynamics.Trajectory(u=u, x=x0[:, None, None], y=np.stack(ys, 1), time_step=0.01), sys


def estimate():
    """The estimates of CORA's tests: unit generators and a diagonal one."""
    G = np.vstack([np.eye(4), np.ones((1, 4))])
    return cora.sets.Zonotope(np.zeros(4), G), cora.sets.Zonotope(np.zeros(4), G)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
