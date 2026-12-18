"""test_linear_sys_dt_conf_synth_dyn - synthesis of R0, W and V by the facets, in Python.
"""

# Authors:       Claude Opus 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# PROPERTY: contDynamics/@linearSysDT/confSynth_dyn.m
# PROPERTY: contDynamics/@linearSysDT/private/priv_conform_unifyTrajectories.m
# PROPERTY: contDynamics/@linearSysDT/private/priv_conform_reachableHalfspaces.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


# the system of confSynth_dyn: W enters every state, V every output
A = np.array([[0.9, 0.1], [-0.1, 0.9]])
B = np.array([[0.0], [0.1]])
C = np.array([[1.0, 0.0]])


def system():
    return cora.dynamics.LinearSysDT(A, 0.1, B=B, C=C, E=np.eye(2), F=[[1.0]])


def suite(rng, M=4, S=3, K=6):
    """Test cases from R0 = 0.05 box, W = diag(0.02, 0.01), V = 0.01, nominal states zero."""
    # the nominal inputs, then per realization a point of every set at every step
    u = rng.uniform(-1, 1, (M, K, 1))
    ys = []
    for _ in range(S):
        x = rng.uniform(-0.05, 0.05, (M, 2))
        y = np.zeros((M, K, 1))
        for k in range(K):
            y[:, k] = x @ C.T + rng.uniform(-0.01, 0.01, (M, 1))
            x = x @ A.T + u[:, k] @ B.T + rng.uniform(-1, 1, (M, 2)) * [0.02, 0.01]
        ys.append(y)
    return cora.dynamics.Trajectory(u=u, x=np.zeros((M, 1, 1, 2)), y=np.stack(ys, 1), time_step=0.1)


def small(G):
    return cora.sets.Zonotope(np.zeros(len(G)), 0.1 * np.asarray(G))


class ConfSynthDyn(unittest.TestCase):
    def test_synthesized_sets_conform(self):
        # the estimate does not conform, the synthesized sets do under both checks
        T = suite(np.random.default_rng(5))
        R0, W, V = small(np.diag([0.05, 0.05])), small(np.diag([0.02, 0.01])), small([[0.01]])
        sys = system()
        self.assertFalse(sys.isconform(T, R0, disturbance_set=W, noise_set=V, tol=1e-9).conform)
        r = sys.conform(T, R0, disturbance_set=W, noise_set=V, constraints="half")
        self.assertTrue(r.feasible)
        s = r.sets
        for alg in ("dyn", "brute_force"):
            ok = sys.isconform(T, s.initial_set, disturbance_set=s.disturbance_set,
                               noise_set=s.noise_set, tol=1e-7, alg=alg)
            self.assertTrue(ok.conform, alg)
        # an impossible bound: no scaling above one, no moved center
        r = sys.conform(T, R0, disturbance_set=W, noise_set=V, constraints="half", a_max=1.0, cp_lim=0.0)
        self.assertFalse(r.feasible)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
