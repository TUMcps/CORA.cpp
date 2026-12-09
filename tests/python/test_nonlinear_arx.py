"""test_nonlinear_arx - the nonlinear ARX model in Python.

The bindings forward: NonlinearARX simulate, general_output_model (with the error maps), reach (the run in
its set) and nonlinear_sys_dt on CORA's example, and identify recovering an equation in the span
of the templates.
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Laura Luetzow
# CORA: contDynamics/@nonlinearARX/nonlinearARX.m
# CORA: contDynamics/@nonlinearARX/simulate.m
# CORA: contDynamics/@nonlinearARX/computeGO.m
# CORA: contDynamics/@nonlinearARX/reach.m
# CORA: contDynamics/@nonlinearARX/nonlinearSysDT.m
# CORA: contDynamics/@nonlinearARX/identify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class NonlinearArx(unittest.TestCase):
    # simulate, general_output_model, reach and the conversion
    def test_runs_and_sets(self):
        sys = cora.dynamics.NonlinearARX(
            lambda y, u: [
                y[0] + u[0] - y[1],
                y[2] + u[1] * cora.tensor.cos(y[0]),
                y[4] + u[3] * cora.tensor.sin(y[0]),
            ],
            3,
            2,
            2,
            0.25,
        )
        # a simulation from the past outputs and the inputs
        y0 = np.array([[1.0, -1.0, 0.3], [0.5, 2.0, -0.7]])
        u = np.array([[0.2, 0.5], [-0.1, 0.3], [0.4, -0.2], [0.0, 0.1], [-0.3, 0.6], [0.1, -0.4]])
        y = np.asarray(sys.simulate(y0, 1.25, u).y)[0, 0]
        np.testing.assert_allclose(y[2], [2.2, 0.57015115293406993, 2.2524412954423689],
                                   atol=1e-12)
        G = sys.general_output_model(6, y0, u)
        np.testing.assert_allclose(np.asarray(G.y)[0], y, atol=1e-12)
        self.assertEqual(np.asarray(G.E).shape, (6, 6, 3, 3))
        Y0 = cora.sets.Zonotope(cora.Tensor(y0.ravel()), 0.05 * cora.Tensor.eye(6))
        U = cora.sets.Zonotope(cora.Tensor([0.0, 0.05]), 0.02 * cora.Tensor.eye(2))
        R = sys.reach(Y0, 1.25, input_set=U, input=u, zonotope_order=50)
        self.assertTrue(np.all(R.time_point[5].contains(y[5][None], tol=1e-9)))
        S = sys.nonlinear_sys_dt()
        self.assertEqual((S.dim, S.input_dim), (6, 6))

    # identify recovers the equation
    def test_identify(self):
        truth = cora.dynamics.NonlinearARX(lambda y, u: [0.5 * y[1] - 0.2 * y[0] + 0.1 * y[1] * y[1]
                                                + 0.3 * u[2]], 1, 1, 2, 0.1)
        rng = np.random.default_rng(2)
        u = rng.uniform(-1, 1, (5, 25, 1))
        y = np.asarray(truth.simulate(rng.uniform(-1, 1, (5, 2, 1)), 2.4, u).y)
        fit = cora.dynamics.NonlinearARX.identify(
            cora.dynamics.Trajectory(u=u, y=y, time_step=0.1), "dmd", order=2, basis="quad"
        )
        w, v = rng.uniform(-1, 1, (8, 2)), rng.uniform(-1, 1, (8, 3))
        np.testing.assert_allclose(np.asarray(fit.next_output(w, v)),
                                   np.asarray(truth.next_output(w, v)), atol=1e-7)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
