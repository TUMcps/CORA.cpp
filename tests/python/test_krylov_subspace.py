"""test_krylov_subspace - the Krylov subspaces and their order tests, in Python

The estimate of Saad on CORA's diagonal example gives at least CORA's order, and the estimates of
Saad and of Wang and Ye hold the error of |v| V e^{H t} e_1 on seeded random systems (dense and
sparse); the zonotope version gives a subspace per nonzero vector; the map of a zonotope in
subspaces of the order of the system is exact and the error box holds the difference at a lower
order; wrong calls raise.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_Saad.m
# CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Saad.m
# CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Wang.m
# CORA: contDynamics/@linearSys/private/priv_exponential_Krylov.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import LinearSys, krylov_subspace
from cora.errors import DimensionMismatch, WrongValue
from cora.sets import Zonotope


# e^M by scaling and squaring of the Taylor series of order 20
def expm(M):
    M = np.asarray(M, dtype=float)
    squarings = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(axis=1).max(), 1e-300)))) + 1)
    X = M / 2**squarings
    term, E = np.eye(len(M)), np.eye(len(M))
    for k in range(1, 21):
        term = term @ X / k
        E = E + term
    for _ in range(squarings):
        E = E @ E
    return E


# a random stable matrix: -2 I plus a random matrix of entries below 0.6 / sqrt(n)
def aux_stable(rng, n):
    return -2 * np.eye(n) + rng.uniform(-0.6, 0.6, (n, n)) / np.sqrt(n)


# |v| V e^{H t} e_1 of a basis
def aux_approximation(B, t):
    return B.norm * B.V @ expm(np.asarray(B.H) * t)[:, 0]


class KrylovSubspace(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    # CORA's testMP_Krylov_errorBounds: the order is at least the one of CORA's table
    def test_saad_on_the_diagonal_example(self):
        N = 100
        A = np.diag((np.arange(1, N + 1) + 1) / (N + 1))
        sys = LinearSys(A, np.zeros((N, 1)))
        x0 = np.linalg.solve(expm(A), np.ones(N))
        # the orders and tolerances of CORA's table
        table = [
            (3, 0.301e-1),
            (5, 0.937e-4),
            (6, 0.388e-5),
            (7, 0.137e-6),
            (8, 0.424e-8),
            (9, 0.119e-9),
            (10, 0.220e-10),
        ]
        # the order found is at least CORA's, and the estimate holds the error
        for order, error in table:
            Z = Zonotope(x0, np.zeros((0, N)))
            opts = dict(time_step=1.0, t_final=1.0, krylov_error=error, krylov_step=1)
            S = krylov_subspace.saad_set(sys, Z, **opts)
            self.assertTrue(S.center.ok)
            self.assertGreaterEqual(S.center.order, order)
            err = np.linalg.norm(aux_approximation(S.center, 1.0) - np.ones(N))
            self.assertLessEqual(err, S.center.bound + 1e-12)

    # the estimates hold the error on random systems, dense and sparse
    def test_estimates_on_random_systems(self):
        rng = np.random.default_rng(4)
        for rep in range(4):
            n = 12 + 6 * rep
            A = aux_stable(rng, n)
            sys = LinearSys(A, np.zeros((n, 1)))
            v = rng.standard_normal(n)
            exact = expm(A) @ v
            B = krylov_subspace.saad(sys, v, time_step=0.1, t_final=1.0, krylov_error=1e-8, krylov_step=3)
            self.assertTrue(B.ok and B.bound <= 1e-8)
            self.assertLessEqual(np.linalg.norm(aux_approximation(B, 1.0) - exact), B.bound + 1e-12)
            W = krylov_subspace.wang(sys, v, time_step=0.05, t_final=1.0, krylov_error=1e-8, krylov_step=3)
            self.assertTrue(W.ok and W.bound <= 1e-8)
            self.assertLessEqual(
                np.linalg.norm(aux_approximation(W, 1.0) - exact), 1e-7 * max(1.0, np.linalg.norm(exact))
            )

    # the zonotope version: a subspace per nonzero vector, none for a zero one
    def test_saad_set(self):
        rng = np.random.default_rng(4)
        n = 20
        sys = LinearSys(aux_stable(rng, n), np.zeros((n, 1)))
        G = rng.standard_normal((3, n))
        G[1] = 0
        S = krylov_subspace.saad_set(
            sys,
            Zonotope(rng.standard_normal(n), G),
            time_step=0.1,
            t_final=1.0,
            krylov_error=1e-6,
            krylov_step=4,
        )
        self.assertIsNotNone(S.center)
        self.assertEqual(len(S.generators), 3)
        self.assertIsNone(S.generators[1])
        self.assertTrue(S.generators[0].ok and S.generators[2].ok)

    # the map of a zonotope: exact at full order, the box holds the difference below it
    def test_exponential(self):
        rng = np.random.default_rng(4)
        for n, order in [(8, 8), (25, 4)]:
            A = aux_stable(rng, n)
            sys = LinearSys(A, np.zeros((n, 1)))
            G = rng.standard_normal((3, n))
            G[1] = 0
            Z = Zonotope(rng.standard_normal(n), G)
            E = krylov_subspace.exponential(sys, Z, 0.2, order)
            Edt = expm(A * 0.2)
            radius = float(np.max(np.abs(np.asarray(E.error.generators))))
            exact = Edt @ np.asarray(Z.center)
            self.assertLessEqual(np.max(np.abs(np.asarray(E.set.center) - exact)), radius + 1e-9)
            got = np.asarray(E.set.generators)[:3]
            self.assertLessEqual(np.max(np.abs(got - np.asarray(Z.generators) @ Edt.T)), radius + 1e-9)
            if order == n:
                self.assertLess(radius, 1e-8)

    # wrong calls raise
    def test_refusals(self):
        sys = LinearSys([[-1.0, 0.0], [0.0, -2.0]], np.zeros((2, 1)))
        with self.assertRaises(DimensionMismatch):
            krylov_subspace.saad(sys, [1.0, 1.0, 1.0], time_step=0.1, t_final=1.0)
        with self.assertRaises(WrongValue):
            krylov_subspace.wang(sys, [1.0, 1.0], time_step=0.1, t_final=1.0, krylov_step=0)
        with self.assertRaises(WrongValue):
            krylov_subspace.exponential(sys, Zonotope([1.0, 1.0], [[1.0, 0.0]]), 0.0, 2)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
