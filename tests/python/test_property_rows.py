"""test_property_rows - printed systems, ranks and vertices on random data, in Python

What a system prints names its class and sizes and its equations; an ellipsoid of lower rank is not
full-dimensional; the vertices of a polytope and of a polynomial zonotope hold what the set holds.
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner, Viktor Kotsev, Victor Gassmann
# CORA: contDynamics/@neurNetContrSys/display.m
# CORA: contDynamics/@nonlinDASys/display.m
# CORA: contDynamics/@nonlinDASys/getPrintSystemInfo.m
# CORA: contDynamics/@nonlinearARX/display.m
# CORA: contDynamics/@nonlinearARX/getPrintSystemInfo.m
# CORA: contSet/@ellipsoid/rank.m
# CORA: contSet/@polytope/vertices_.m
# CORA: contSet/@polyZonotope/polygon.m
# PROPERTY: contDynamics/@neurNetContrSys/display.m
# PROPERTY: contDynamics/@nonlinDASys/display.m
# PROPERTY: contDynamics/@nonlinDASys/getPrintSystemInfo.m
# PROPERTY: contDynamics/@nonlinearARX/display.m
# PROPERTY: contDynamics/@nonlinearARX/getPrintSystemInfo.m
# PROPERTY: contSet/@ellipsoid/rank.m
# PROPERTY: contSet/@polytope/vertices_.m
# PROPERTY: contSet/@polyZonotope/polygon.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import unittest

import cora
import numpy as np


class Printed(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # the JSON object of a system names its class and sizes and has one field per equation
    def assert_printed(self, sys, kind, fields):
        data = json.loads(sys.to_json())
        self.assertEqual(data["type"], kind)
        self.assertTrue(set(fields) <= set(data["fields"]), data["fields"])
        self.assertTrue(str(sys).startswith(kind + " ("))
        return data["fields"]

    def test_differential_algebraic(self):
        rng = np.random.default_rng(1)
        # x_i' = y x_i with the constraint y = a x_1, so the printed constraint holds a
        for n in [1, 2, 3]:
            a = float(rng.integers(2, 9))
            sys = cora.dynamics.NonlinDASys(
                lambda x, y, u, n=n: [y[0] * x[i] for i in range(n)],
                lambda x, y, u, a=a: [y[0] - a * x[0]],
                n,
            )
            fields = self.assert_printed(sys, "NonlinDASys", [f"x{i + 1}'" for i in range(n)] + ["g1"])
            self.assertIn(f"{int(a)}*x1", fields["g1"])

    def test_autoregressive(self):
        for n, order in [(1, 1), (2, 3)]:
            # y_i(k) = 3 y_i + u over an order of past outputs
            sys = cora.dynamics.NonlinearARX(
                lambda y, u, n=n: [3 * y[i] + u[0] for i in range(n)], n, 1, order, 0.1
            )
            fields = self.assert_printed(sys, "NonlinearARX", [f"y{i + 1}(k)" for i in range(n)])
            self.assertEqual(fields["order"], order)

    def test_network_controlled(self):
        for dt in [0.1, 0.25]:
            plant = cora.dynamics.NonlinearSys(lambda x, u: [u[0] - x[0]], 1, 1)
            net = cora.nn.NeuralNetwork([cora.nn.Linear(np.array([[0.5]]), np.array([0.0])), cora.nn.Tanh()])
            sys = cora.dynamics.NeurNetContrSys(plant, net, dt)
            fields = self.assert_printed(sys, "NeurNetContrSys", ["plant", "nn", "dt"])
            self.assertEqual(fields["dt"], dt)


class Sets(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # Q = F F' of r columns has rank r: full-dimensional exactly if r = n
    def test_rank(self):
        rng = np.random.default_rng(2)
        for n, r in [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]:
            F = rng.standard_normal((n, r))
            E = cora.sets.Ellipsoid(np.zeros(n), F @ F.T)
            self.assertEqual(bool(E.is_full_dim()), r == n)

    # the vertices attain the support of the rows, so every point of the set is in their hull
    def test_polytope_vertices(self):
        rng = np.random.default_rng(3)
        for _ in range(6):
            hi, lo = rng.uniform(0.5, 2, 2), rng.uniform(-2, -0.5, 2)
            A = np.vstack([np.eye(2), -np.eye(2), [[1.0, 1.0]]])
            b = np.concatenate([hi, -lo, [hi.sum() - 0.2]])
            P = cora.sets.Polytope(A, b)
            V = np.asarray(P.vertices()).reshape(-1, 2)
            self.assertEqual(len(V), 5)
            self.assertTrue(np.all(A @ V.T <= b[:, None] + 1e-9))
            for d in rng.standard_normal((5, 2)):
                # the support of the polytope is the largest one of its vertices
                support = float(np.squeeze(P.support_function(d)))
                self.assertAlmostEqual(float(np.max(V @ d)), support, places=8)

    # the polygon around a polynomial zonotope holds its points
    def test_polynomial_zonotope_polygon(self):
        rng = np.random.default_rng(4)
        for _ in range(4):
            G = rng.uniform(-1, 1, (2, 2))
            pz = cora.sets.PolyZonotope(np.zeros(2), G, np.zeros((0, 2)), np.array([[1, 0], [0, 2]]), [1, 2])
            V = np.asarray(pz.vertices()).reshape(-1, 2)
            for a, b in rng.uniform(-1, 1, (30, 2)):
                p = a * G[0] + b * b * G[1]
                for d in rng.standard_normal((4, 2)):
                    self.assertLessEqual(float(p @ d), float(np.max(V @ d)) + 1e-8)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
