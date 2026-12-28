"""test_nonlinear_sys_dt_observe - NonlinearSysDT observe in Python.

The bindings forward: every observer of a nonlinear system encloses the states of random runs (fixed
seed) with input, disturbance and noise; another observer is refused.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@contDynamics/observe.m
# CORA: contDynamics/@nonlinearSysDT/executeObserver.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadA.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadB.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadC.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinA.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinB.m
# CORA: contDynamics/@nonlinearSysDT/private/priv_observe_intersectionFreeAdaptive.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Observe(unittest.TestCase):
    # every observer encloses the states of a random run
    def test_estimates_enclose_the_state(self):
        sys = cora.dynamics.NonlinearSysDT(
            lambda x, u: [0.9 * x[0] + 0.2 * x[1] + 0.05 * cora.tensor.sin(x[1]) + 0.1 * u[0],
                          -0.1 * x[0] + 0.8 * x[1] + 0.05 * x[0] * x[0]],
            dim=2, time_step=0.1, inputs=1, g=lambda x, u: [x[0] - 0.5 * x[1]], outputs=1)
        X0 = cora.sets.Zonotope(np.array([0.5, -0.3]), 0.2 * np.eye(2))
        W = cora.sets.Zonotope(np.zeros(2), 0.01 * np.eye(2))
        V = cora.sets.Zonotope(np.zeros(1), 0.02 * np.eye(1))
        # a run of the system with noise on the output and the state
        rng = np.random.default_rng(1)
        x, y, u = [np.array([0.55, -0.35])], [], rng.uniform(-1, 1, (8, 1))
        for k in range(8):
            y.append(sys.output(x[-1], u[k]) + rng.uniform(-0.02, 0.02, 1))
            x.append(sys.next_state(x[-1], u[k]) + rng.uniform(-0.01, 0.01, 2))
        for name in ["frad_a", "frad_b", "frad_c", "vol_min_a", "vol_min_b"]:
            R = sys.observe(X0, np.array(y), disturbance_set=W, noise_set=V, input=u, alg=name,
                            tensor_order=3, zonotope_order=3)
            self.assertEqual(R.algorithm, name)
            self.assertEqual(len(R.time_point), 8)
            for k, S in enumerate(R.time_point):
                self.assertTrue(np.all(S.contains(x[k], tol=1e-8)), f"{name} at {k}")
        with self.assertRaisesRegex(Exception, "nom_g"):
            sys.observe(X0, np.array(y), alg="nom_g")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
