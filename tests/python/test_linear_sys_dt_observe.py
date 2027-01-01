"""test_linear_sys_dt_observe - LinearSysDT observe in Python.

The bindings forward: every observer encloses the states of a random run (fixed seed) of a system
with input, offsets, disturbance and noise; the two-dimensional system of CORA's
test_linearSysDT_observe_02_2dim gives CORA's last estimates; options by keyword. The
gains are those of a Riccati iteration of the test, or those the observers compute.
"""

# Authors:       Claude Opus 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@linearSysDT/executeObserver.m
# CORA: contDynamics/@linearSysDT/post.m
# CORA: contDynamics/@contDynamics/observe_stripBased.m
# CORA: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_I.m
# CORA: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_II.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_FRadA.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_FRadB.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_FRadC.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_volMinA.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_volMinB.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_PRadA.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_PRadB.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_PRadC.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_PRadD.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_PRadE.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_NomG.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_HinfG.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_interval.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_intersectionFree.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_intersectionFreeAdaptive.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_CZN_A.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_CZN_B.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_A.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_B.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_C.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_D.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_ROPO.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_RauchTungStriebel.m
# PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ROPO.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_HinfG.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_NomG.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadA.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadB.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadC.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadD.m
# CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadE.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Observe(unittest.TestCase):
    # every observer encloses the states of a random run
    def test_estimates_enclose_the_state(self):
        sys, L = aux_system(), aux_gain()
        X0 = cora.sets.Zonotope(np.array([1.0, -0.5, 0.2]), 0.3 * np.eye(3))
        W = cora.sets.Zonotope(np.array([0.01, 0.0]), np.array([[0.05, 0.0], [0.01, 0.04]]))
        V = cora.sets.Zonotope(np.array([0.0, 0.02]), np.array([[0.03, 0.01], [0.0, 0.05]]))
        x, y, u = aux_run(10, np.random.default_rng(3), X0, W, V)
        lam = np.linalg.solve(A, L)
        observers = [("frad_a", {}), ("frad_b", {}), ("frad_c", {}),
                     ("vol_min_a", {"zonotope_order": 2}), ("vol_min_b", {}),
                     ("prad_a", {"gain": lam}), ("prad_b", {"gain": lam}),
                     ("prad_c", {"gain": lam}), ("prad_d", {"gain": lam}),
                     ("prad_e", {"gain": L}), ("nom_g", {"gain": L, "zonotope_order": 3}),
                     ("hinf_g", {"gain": L}), ("czn_a", {}), ("czn_b", {}), ("ropo", {})]
        # and with the gains they compute
        observers += [(f"prad_{x}", {}) for x in "abcde"] + [("nom_g", {}), ("hinf_g", {})]
        for name, options in observers:
            R = sys.observe(X0, y, disturbance_set=W, noise_set=V, input=u, alg=name, **options)
            self.assertEqual(R.algorithm, name)
            self.assertEqual(len(R.time_point), 10)
            for i, S in enumerate(R.time_point):
                self.assertTrue(np.all(S.contains(x[i], tol=1e-8)), f"{name} at {i}")

    # the smoother returns one point per measurement
    def test_smoother_gives_points(self):
        sys = cora.dynamics.LinearSysDT(np.eye(1), C=np.eye(1), time_step=1.0)
        S = cora.sets.Zonotope(np.zeros(1), np.array([[1 / 0.33]]))
        origin = cora.sets.Zonotope(np.zeros(1), np.zeros((1, 1)))
        y = np.array([[0.0], [2.0], [2.0]])
        R = sys.observe(origin, y, disturbance_set=S, noise_set=S, alg="rauch_tung_striebel")
        points = [float(np.squeeze(Z.center())) for Z in R.time_point]
        np.testing.assert_allclose(points, [0.0, 1.2, 1.6], atol=1e-9)

    # the ellipsoidal observers enclose the states of a run
    def test_ellipsoids_enclose_the_state(self):
        sys = aux_system()
        X0 = cora.sets.Ellipsoid(np.array([1.0, -0.5, 0.2]), 0.2 * np.eye(3))
        W = cora.sets.Ellipsoid(np.array([0.0, 0.01]), np.diag([0.004, 0.002]))
        V = cora.sets.Ellipsoid(np.array([0.01, 0.0]), np.diag([0.003, 0.004]))
        # points of the ellipsoids: inside the inscribed boxes
        Zx = cora.sets.Zonotope(np.array([1.0, -0.5, 0.2]), 0.25 * np.eye(3))
        Zw = cora.sets.Zonotope(np.array([0.0, 0.01]), np.diag([0.04, 0.03]))
        Zv = cora.sets.Zonotope(np.array([0.01, 0.0]), np.diag([0.035, 0.04]))
        x, y, u = aux_run(10, np.random.default_rng(5), Zx, Zw, Zv)
        for name, options in [("eso_a", {}), ("eso_b", {}), ("eso_c", {}), ("eso_d", {}),
                              ("eso_d", {"gain": aux_gain()})]:
            R = sys.observe(X0, y, disturbance_set=W, noise_set=V, input=u, alg=name, **options)
            for i, S in enumerate(R.time_point):
                self.assertTrue(np.all(S.contains(x[i], tol=1e-8)), f"{name} at {i}")

    # CORA's last estimates of test_linearSysDT_observe_02_2dim
    def test_cora_two_dim(self):
        sys = cora.dynamics.LinearSysDT(np.array([[0.0, -0.5], [1.0, 1.0]]), 1.0,
                                        C=np.array([[-2.0, 1.0]]))
        y = np.array([0.0234670727523143, -4.3282364718962034, -4.1973096745991345,
                      -1.9546081148402012, 0.0983604258227819, 1.1666132024783362,
                      1.1073176387179109, 0.4263920687095986, -0.0092682185713610,
                      -0.3069527304071071, -0.1292621672249405, -0.0195793311301101,
                      -0.0751745657276915, 0.0774426557519688, 0.2618198630568284,
                      -0.0222441951122745, 0.0464232298590576, -0.1385809053684645,
                      0.0876767710448164, -0.1094667337318030]).reshape(20, 1)
        # the sets, and CORA's last estimate of each observer as [inf; sup]
        R0 = cora.sets.Zonotope(np.zeros(2), 3.0 * np.eye(2))
        W = cora.sets.Zonotope(np.zeros(2), np.array([[-0.12, 0.02]]))
        V = cora.sets.Zonotope(np.zeros(1), np.array([[0.2]]))
        cases = {"vol_min_b": [-0.1148743303581211, -0.3792153944480451, 0.1411256696418790,
                               0.2127846055519550],
                 "frad_a": [-0.1252836718233518, -0.3590605415736482, 0.1755077905850537,
                            0.3031460898598283],
                 "czn_a": [-0.1062309346120359, -0.2540037859300612, 0.1411256696418789,
                           0.2127846055519550]}
        for name, box in cases.items():
            R = sys.observe(R0, y, disturbance_set=W, noise_set=V, alg=name, zonotope_order=20)
            I = R.time_point[-1].interval()
            np.testing.assert_allclose(np.asarray(I.inf), box[:2], atol=1e-6)
            np.testing.assert_allclose(np.asarray(I.sup), box[2:], atol=1e-6)

    # a gain of the wrong shape is refused, and a system that no gain makes contract
    def test_wrong_gain_raises(self):
        X0 = cora.sets.Zonotope(np.zeros(3), np.eye(3))
        with self.assertRaises(cora.errors.DimensionMismatch):
            aux_system().observe(X0, np.zeros((2, 2)), alg="nom_g", gain=np.eye(3))
        blind = cora.dynamics.LinearSysDT(np.diag([1.2, 0.5]), 1.0, C=np.array([[0.0, 1.0]]))
        with self.assertRaises(cora.errors.SolverIssue):
            blind.observe(cora.sets.Zonotope(np.zeros(2), np.eye(2)), np.zeros((2, 1)), alg="nom_g")


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

A = np.array([[0.9, 0.2, 0.0], [-0.1, 0.8, 0.1], [0.05, 0.0, 0.7]])
B = np.array([[0.5], [0.0], [1.0]])
C = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.3]])
E = np.array([[1.0, 0.0], [0.2, 0.5], [0.0, 1.0]])
F = np.array([[0.5, 0.1], [0.0, 0.4]])
c = np.array([0.01, -0.02, 0.0])
k = np.array([0.1, -0.1])


def aux_system():
    """The system of the runs: three states, one input, two outputs, offsets and feedthrough."""
    return cora.dynamics.LinearSysDT(A, 0.1, B=B, c=c, C=C, D=np.array([[0.1], [0.0]]), k=k, E=E,
                                     F=F)


def aux_gain():
    """A stabilizing gain: the stationary Riccati iteration with the covariances E E' and F F'."""
    P = np.eye(3)
    for _ in range(200):
        S = C @ P @ C.T + F @ F.T
        L = A @ P @ C.T @ np.linalg.inv(S)
        P = A @ P @ A.T + E @ E.T - L @ S @ L.T
    return L


def aux_run(K, rng, X0, W, V):
    """A run of K steps: x(0) in X0, w in W and v in V from the generators, u in [-1, 1]."""
    def point(Z, dim):
        G = np.asarray(Z.generators)
        return np.asarray(Z.center) + rng.uniform(-1.0, 1.0, G.shape[0]) @ G if G.size else np.zeros(dim)

    x, xs, ys = point(X0, 3), [], []
    u = rng.uniform(-1.0, 1.0, (K, 1))
    for i in range(K):
        xs.append(x)
        ys.append(C @ x + np.array([0.1 * u[i, 0], 0.0]) + k + F @ point(V, 2))
        x = A @ x + B @ u[i] + c + E @ point(W, 2)
    return np.array(xs), np.array(ys), u


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
