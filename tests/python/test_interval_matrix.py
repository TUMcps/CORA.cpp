"""test_interval_matrix - interval matrices: a cora.sets.Interval of matrix bounds, as CORA's intervalMatrix

The constructors, the bounds, the sums, the norms, the squares, the powers and the matrix
exponential (cora.dynamics.mat_exp).
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       03-November-2026
# Last update:   17-November-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner, Ivan Brkan, Victor Gassmann
# CORA: matrixSet/@intervalMatrix/abs.m
# CORA: matrixSet/@intervalMatrix/center.m
# CORA: matrixSet/@intervalMatrix/contains.m
# CORA: matrixSet/@intervalMatrix/dependentTerms.m
# CORA: matrixSet/@intervalMatrix/dim.m
# CORA: matrixSet/@intervalMatrix/display.m
# CORA: matrixSet/@intervalMatrix/exactSquare.m
# CORA: matrixSet/@intervalMatrix/expm.m
# CORA: matrixSet/@intervalMatrix/expmAbsoluteBound.m
# CORA: matrixSet/@intervalMatrix/expmDifferentAlgorithms.m
# CORA: matrixSet/@intervalMatrix/expmInd.m
# CORA: matrixSet/@intervalMatrix/expmIndMixed.m
# CORA: matrixSet/@intervalMatrix/expmMixed.m
# CORA: matrixSet/@intervalMatrix/expmNormInf.m
# CORA: matrixSet/@intervalMatrix/expmTaylorHornerScaling.m
# CORA: matrixSet/@intervalMatrix/exponentialRemainder.m
# CORA: matrixSet/@intervalMatrix/generateRandom.m
# CORA: matrixSet/@intervalMatrix/infNorm.m
# CORA: matrixSet/@intervalMatrix/infimum.m
# CORA: matrixSet/@intervalMatrix/interval.m
# CORA: matrixSet/@intervalMatrix/intervalMatrix.m
# CORA: matrixSet/@intervalMatrix/mpower.m
# CORA: matrixSet/@intervalMatrix/mtimes.m
# CORA: matrixSet/@intervalMatrix/norm.m
# CORA: matrixSet/@intervalMatrix/plus.m
# CORA: matrixSet/@intervalMatrix/powers.m
# CORA: matrixSet/@intervalMatrix/rad.m
# CORA: matrixSet/@intervalMatrix/representsa.m
# CORA: matrixSet/@intervalMatrix/supremum.m
# CORA: matrixSet/@intervalMatrix/vertices.m
# CORA: matrixSet/@intervalMatrix/volume.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Bounds(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_constructors(self):
        A = interval_matrix(np.array([[1.0, -2.0], [0.0, 3.0]]), np.array([[0.5, -1.0], [0.0, 2.0]]))
        np.testing.assert_allclose(A.inf, [[0.5, -3.0], [0.0, 1.0]])
        np.testing.assert_allclose(A.sup, [[1.5, -1.0], [0.0, 5.0]])
        P = interval_matrix(np.array([[1.0, 2.0]]))
        np.testing.assert_allclose(P.inf, [[1.0, 2.0]])
        self.assertEqual(EXAMPLE.inf.shape, (2, 2))
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            interval_matrix(np.ones((2, 2)), np.ones((1, 3)))

    def test_abs_center_infimum(self):
        np.testing.assert_allclose(EXAMPLE.abs().sup, [[2, 1], [3, 2]])
        np.testing.assert_allclose(EXAMPLE.center, [[1.5, 0], [1.5, 2]])
        np.testing.assert_allclose(EXAMPLE.inf, [[1, -1], [0, 2]])
        rng = np.random.default_rng(1)
        A = random_matrix(rng, 3, 1.0)
        self.assertTrue(np.all(A.contains(A.center)))
        self.assertTrue(all(np.all(np.abs(member(A, rng)) <= A.abs().sup + 1e-15) for _ in range(20)))

    # containment
    def test_contains(self):
        out = np.array([[1.0, -1.0], [3.5, 2.0]])
        self.assertTrue(np.all(EXAMPLE.contains(EXAMPLE.center)))
        self.assertFalse(np.all(EXAMPLE.contains(out)))
        self.assertTrue(np.all(EXAMPLE.contains(out, tol=0.2)))
        self.assertFalse(np.all(EXAMPLE.contains(out, tol=0.05)))
        self.assertTrue(np.all(EXAMPLE.contains(EXAMPLE.center, "approx")))
        self.assertTrue(np.all(EXAMPLE.contains(EXAMPLE.center)))
        with self.assertRaises(cora.errors.DimensionMismatch):
            EXAMPLE.contains(np.ones((1, 3)))
        with self.assertRaises(cora.errors.WrongValue):
            EXAMPLE.contains(EXAMPLE.center, "other")
        with self.assertRaises(cora.errors.WrongValue):
            EXAMPLE.contains(EXAMPLE.center, tol=-1.0)

    def test_norms(self):
        self.assertEqual(EXAMPLE.infinity_norm(), 5.0)
        self.assertEqual(EXAMPLE.norm(1), 5.0)
        self.assertEqual(EXAMPLE.norm(float("inf")), 5.0)
        self.assertAlmostEqual(EXAMPLE.norm("fro"), np.sqrt(18.0))
        with self.assertRaises(cora.errors.WrongValue):
            EXAMPLE.norm()  # CORA's default 2 is refused


# the exact square and the dependent terms
class Squares(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_exact_square(self):
        S = EXAMPLE.exact_square()
        np.testing.assert_allclose(S.inf, [[-2, -4], [0, 1]])
        np.testing.assert_allclose(S.sup, [[7, 4], [12, 7]])
        with self.assertRaises(cora.errors.DimensionMismatch):
            interval_matrix(np.ones((1, 3))).exact_square()

    def test_dependent_terms(self):
        M = np.array([[1.0, 2.0], [3.0, 4.0]])
        square, H = cora.dynamics.mat_exp.dependent_terms(interval_matrix(M), 0.5)
        np.testing.assert_allclose(square.center, 0.25 * M @ M)
        np.testing.assert_allclose(H.center, np.eye(2) + 0.5 * M + 0.125 * M @ M)
        rng = np.random.default_rng(2)
        A = random_matrix(rng, 3, 0.7)
        square, H = cora.dynamics.mat_exp.dependent_terms(A, 1.0)
        for _ in range(30):
            X = member(A, rng)
            self.assertTrue(np.all(square.contains(X @ X, tol=1e-12)))
            # dependent terms contain the powers
            self.assertTrue(np.all(H.contains(np.eye(3) + X + X @ X / 2, tol=1e-12)))

    def test_matrix_power(self):
        A = interval_matrix(cora.sets.Interval.matrix(np.array([[1.0, 0.0], [0.0, 1.0]]),
                                                     np.array([[2.0, 1.0], [0.0, 1.0]])))
        np.testing.assert_allclose(A.matrix_power(2).sup, [[4, 3], [0, 1]])
        np.testing.assert_allclose(A.matrix_power(3).sup, [[8, 7], [0, 1]])
        # ** is the elementwise power of every Interval
        np.testing.assert_allclose((A ** 3).sup, [[8, 1], [0, 1]])
        np.testing.assert_allclose(A.matrix_power(0).inf, np.eye(2))
        S = interval_matrix(cora.sets.Interval.matrix(np.array([[-1.0]]), np.array([[1.0]])))
        np.testing.assert_allclose(S.matrix_power(2).inf, [[-1.0]])
        with self.assertRaises(cora.errors.WrongValue):
            A.matrix_power(-1)

    def test_products(self):
        M = np.array([[1.0, 0.0], [2.0, -1.0]])
        np.testing.assert_allclose((EXAMPLE @ M).inf, [[-1, -1], [4, -2]])
        np.testing.assert_allclose((M @ EXAMPLE).sup, [[2, 1], [4, 0]])
        np.testing.assert_allclose((-2.0 * EXAMPLE).inf, [[-4, -2], [-6, -4]])
        np.testing.assert_allclose((EXAMPLE * 2.0).sup, [[4, 2], [6, 4]])
        P = EXAMPLE @ EXAMPLE
        self.assertTrue(np.all(P.contains(EXAMPLE.center @ EXAMPLE.center)))
        Z = cora.sets.Zonotope(np.array([1.0, 1.0]), np.eye(2))
        # products with sets
        R = EXAMPLE @ Z
        np.testing.assert_allclose(R.center, [1.5, 3.5])
        self.assertEqual((EXAMPLE @ cora.sets.EmptySet(2)).dim, 2)
        with self.assertRaises(cora.errors.DimensionMismatch):
            EXAMPLE @ np.ones((3, 1))
        with self.assertRaises(TypeError):
            EXAMPLE @ "text"


class Exponential(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_remainder(self):
        S = interval_matrix(np.array([[0.0]]), np.array([[1.0]]))
        W = np.e - 2.5
        E = cora.dynamics.mat_exp.exponential_remainder(S, 2)
        np.testing.assert_allclose([E.inf[0, 0], E.sup[0, 0]], [-W, W])  # a 1 x 1 matrix
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.dynamics.mat_exp.exponential_remainder(interval_matrix(np.ones((1, 3))), 2)

    def test_expm_independent_from_a_power(self):
        rng = np.random.default_rng(4)
        A = random_matrix(rng, 2, 0.3)
        R = cora.dynamics.mat_exp.expm_independent(A, 8, initial_order=3, initial_power=A.matrix_power(3))
        X = member(A, rng)
        self.assertTrue(np.all(R.enclosure.contains(exponential(X) - np.eye(2) - X - X @ X / 2, tol=1e-12)))
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.expm_independent(A, -1)

    # the mixed form: independent terms above a power
    def test_expm_mixed(self):
        rng = np.random.default_rng(5)
        A = random_matrix(rng, 3, 0.3)
        R = cora.dynamics.mat_exp.expm_mixed(A, 1.0, 3, 9)
        total = interval_matrix(R.enclosure + R.enclosure_rest)
        for _ in range(20):
            self.assertTrue(np.all(total.contains(exponential(member(A, rng)), tol=1e-12)))
        self.assertEqual((len(R.powers), len(R.powers2)), (3, 6))
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.expm_mixed(A, 1.0, 1, 9)


class SumsAndQueries(unittest.TestCase):
    # the tests of this class run on the eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_plus(self):
        M = np.array([[1.0, 2.0], [3.0, 4.0]])
        S = EXAMPLE + EXAMPLE
        np.testing.assert_allclose(S.inf, [[2, -2], [0, 4]])
        np.testing.assert_allclose(S.sup, [[4, 2], [6, 4]])
        for T in (EXAMPLE + M, M + EXAMPLE):
            np.testing.assert_allclose(T.inf, [[2, 1], [3, 6]])
            np.testing.assert_allclose(T.sup, [[3, 3], [6, 6]])
        np.testing.assert_allclose((1.0 + EXAMPLE).inf, [[2, 0], [1, 3]])
        np.testing.assert_allclose((EXAMPLE + 1.0).sup, [[3, 2], [4, 3]])
        rng = np.random.default_rng(12)
        A, B = random_matrix(rng, 3, 1.0), random_matrix(rng, 3, 0.5)
        self.assertTrue(all((A + B).contains(member(A, rng) + member(B, rng), tol=1e-12) for _ in range(20)))
        with self.assertRaises(cora.errors.DimensionMismatch):
            EXAMPLE + np.ones((1, 3))
        with self.assertRaises(TypeError):
            EXAMPLE + "x"

    def test_powers(self):
        # powers
        P = cora.dynamics.mat_exp.powers(EXAMPLE, 3)
        self.assertEqual(len(P), 3)
        np.testing.assert_allclose(P[0].inf, EXAMPLE.inf)
        np.testing.assert_allclose(P[1].inf, [[-2, -4], [0, 1]])
        np.testing.assert_allclose(P[1].sup, [[7, 4], [12, 7]])
        np.testing.assert_allclose(P[2].sup, (P[1] @ EXAMPLE).sup)
        Q = cora.dynamics.mat_exp.powers(EXAMPLE, 5, initial_order=3, initial_power=P[1])
        self.assertEqual(len(Q), 3)
        np.testing.assert_allclose(Q[1].inf, (P[1] @ EXAMPLE).inf)
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.powers(EXAMPLE, 3, initial_order=0, initial_power=EXAMPLE)
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.powers(EXAMPLE, 3, initial_order=2)

    def test_rad_and_supremum(self):
        np.testing.assert_allclose(EXAMPLE.half_width, [[0.5, 1], [1.5, 0]])
        np.testing.assert_allclose(EXAMPLE.sup, [[2, 1], [3, 2]])
        A = interval_matrix(np.array([[1.0, -2.0]]), np.array([[0.5, -1.0]]))
        np.testing.assert_allclose(A.half_width, [[0.5, 1.0]])

    def test_representsa(self):
        point = interval_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
        # the classes it represents
        zero = interval_matrix(np.zeros((2, 2)))
        self.assertTrue(point.representsa("point") and zero.representsa("origin"))
        self.assertFalse(EXAMPLE.representsa("point") or point.representsa("origin"))
        self.assertTrue(EXAMPLE.representsa("interval"))
        thin = interval_matrix(point.center, np.full((2, 2), 1e-6))
        self.assertFalse(thin.representsa("point", tol=1e-9))
        self.assertTrue(thin.representsa("point", tol=1e-5))
        with self.assertRaises(cora.errors.WrongValue):
            EXAMPLE.representsa("nothing")
        with self.assertRaises(cora.errors.NotSupported):
            EXAMPLE.representsa("polygon")

    def test_volume(self):
        box = interval_matrix(cora.sets.Interval.matrix(np.zeros((2, 2)), np.array([[1.0, 2.0], [3.0, 4.0]])))
        self.assertEqual(box.volume(), 24.0)
        self.assertEqual(EXAMPLE.volume(), 0.0)

    def test_vertices(self):
        V = EXAMPLE.vertex_matrices()
        self.assertEqual(len(V), 1)
        self.assertEqual(V[0].shape, (8, 2, 2))
        np.testing.assert_allclose(V[0][0], [[1, -1], [0, 2]])
        # vertices
        np.testing.assert_allclose(V[0][1], [[1, 1], [0, 2]])
        np.testing.assert_allclose(V[0][7], [[2, 1], [3, 2]])
        self.assertTrue(all(EXAMPLE.contains(v, tol=0.0) for v in V[0]))
        with self.assertRaises(cora.errors.NotSupported):
            interval_matrix(np.zeros((5, 5)), np.ones((5, 5))).vertex_matrices()


class MoreOperations(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_shape_and_bounds(self):
        wide = interval_matrix(np.array([[1.0, 2.0, 3.0]]))
        self.assertEqual((EXAMPLE.inf.shape, wide.inf.shape), ((2, 2), (1, 3)))
        np.testing.assert_allclose(EXAMPLE.inf, [[1, -1], [0, 2]])
        np.testing.assert_allclose(EXAMPLE.sup, [[2, 1], [3, 2]])

    def test_dim(self):
        # dim is the rows, as CORA's dim(A, 1); the columns are those of the bounds
        wide = interval_matrix(np.array([[1.0, 2.0, 3.0]]))
        self.assertEqual((EXAMPLE.dim, EXAMPLE.inf.shape), (2, (2, 2)))
        self.assertEqual((wide.dim, wide.inf.shape), (1, (1, 3)))

    def test_display(self):
        text = repr(EXAMPLE)
        self.assertEqual(text, "<Interval (2 × 2 matrix)>")
        self.assertIn("│ inf  ", str(EXAMPLE))
        self.assertIn("sup  ", str(EXAMPLE))

    # random matrices
    def test_generate_random(self):
        rng = cora.Rng(28)
        for _ in range(20):
            A = cora.sets.Interval.generate_random_matrix(rng)
            # an n x 1 matrix reads as a column vector, as the bounds of every Interval
            cols = A.inf.shape[1] if A.inf.ndim == 2 else 1
            self.assertTrue(1 <= A.inf.shape[0] <= 10 and 1 <= cols <= 10)
            self.assertTrue(np.all(A.half_width >= 0) and np.all(A.half_width <= 10 + 1e-9))
        self.assertEqual(cora.sets.Interval.generate_random_matrix(rng, dimension=(3, 4)).inf.shape, (3, 4))
        # a given center and one radius for every entry
        center = np.arange(6.0).reshape(2, 3)
        A = cora.sets.Interval.generate_random_matrix(rng, center=center, max_radius=0.5)
        np.testing.assert_allclose(A.center, center, atol=1e-12)
        np.testing.assert_allclose(A.half_width, 0.5, atol=1e-12)
        # one seed, one matrix; invalid options are refused
        a, b = cora.Rng(5), cora.Rng(5)
        np.testing.assert_array_equal(cora.sets.Interval.generate_random_matrix(a).inf,
                                      cora.sets.Interval.generate_random_matrix(b).inf)
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Interval.generate_random_matrix(rng, max_radius=-1.0)
        with self.assertRaises(cora.errors.WrongValue):
            cora.sets.Interval.generate_random_matrix(rng, dimension=(0, 2))
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            cora.sets.Interval.generate_random_matrix(rng, center=np.ones((1, 2)),
                                                 max_radius=np.ones((2, 2)))

    # closed-form bounds
    def test_closed_form_bounds(self):
        A = interval_matrix(np.array([[0.2]]), np.array([[0.1]]))
        self.assertAlmostEqual(float(cora.dynamics.mat_exp.expm_norm_infinity(A, 1.0)),
                               0.01 / 0.765 + 0.1 / 0.85, places=12)
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.expm_norm_infinity(A, -1.0)
        B = interval_matrix(np.array([[0.5]]), np.array([[0.5]]))
        np.testing.assert_allclose(
            cora.dynamics.mat_exp.expm_absolute_bound(B, 1.0), [[4.0 / 3.0]], rtol=1e-12
        )
        # the absolute bound is the limit of the block recursion
        C = interval_matrix(np.array([[0.3, -0.2], [0.1, 0.4]]), np.array([[0.1, 0.05], [0.02, 0.1]]))
        absC, S, n = np.abs(C.center), C.half_width, 2
        O = np.zeros((n, n))
        G = np.block([[absC / 2, O, O], [S / 2, (absC + S) / 2, O], [O, np.eye(n), np.eye(n)]])
        limit = np.linalg.matrix_power(G, 300) @ np.vstack([absC, S, O])
        np.testing.assert_allclose(
            cora.dynamics.mat_exp.expm_absolute_bound(C, 1.0), limit[2 * n :], atol=1e-9
        )
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.dynamics.mat_exp.expm_absolute_bound(interval_matrix(np.ones((1, 3))), 1.0)

    def test_taylor_horner_scaling(self):
        A = interval_matrix(np.array([[-1.0]]))
        for style in (0, 1):
            E = cora.dynamics.mat_exp.expm_taylor_horner_scaling(A, 2, style)
            np.testing.assert_allclose([E.inf[0, 0], E.sup[0, 0]], [5 / 18, 13 / 18], rtol=1e-12)
        # the Taylor Horner scaling
        self.assertTrue(
            cora.dynamics.mat_exp.expm_taylor_horner_scaling(A, 2, 2).contains(np.array([[np.exp(-1.0)]]))
        )
        self.assertIsNone(
            cora.dynamics.mat_exp.expm_taylor_horner_scaling(interval_matrix(np.array([[5.0]])), 2, 0)
        )
        # random matrices of the set are inside every algorithm's enclosure
        rng = np.random.default_rng(38)
        S = random_matrix(rng, 3, 0.3)
        for style in (0, 1, 2):
            E = cora.dynamics.mat_exp.expm_taylor_horner_scaling(S, 8, style, 2)
            self.assertTrue(all(E.contains(exponential(member(S, rng)), tol=1e-12) for _ in range(20)))
        for style in (0, 1, 2, 4):
            E = cora.dynamics.mat_exp.expm_different_algorithms(S, 8, style)
            self.assertTrue(all(E.contains(exponential(member(S, rng)), tol=1e-12) for _ in range(20)))
        np.testing.assert_array_equal(cora.dynamics.mat_exp.expm_different_algorithms(S, 6, 4).inf,
                                      cora.dynamics.mat_exp.expm(S, 6).enclosure.inf)
        np.testing.assert_array_equal(cora.dynamics.mat_exp.expm_different_algorithms(S, 6, 1).inf,
                                      cora.dynamics.mat_exp.expm_taylor_horner_scaling(S, 6, 1).inf)
        # invalid styles and orders are refused
        series = cora.dynamics.mat_exp.expm_taylor_horner_scaling
        for call in (lambda: series(A, 3, 3), lambda: series(A, 3, 4), lambda: series(A, 0, 1),
                     lambda: cora.dynamics.mat_exp.expm_different_algorithms(A, 3, 3)):
            with self.assertRaises(cora.errors.WrongValue):
                call()

    def test_independent_mixed(self):
        N = interval_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
        # the mixed independent exponential
        R = cora.dynamics.mat_exp.expm_independent_mixed(N, 2, 5)
        np.testing.assert_allclose(R.enclosure.inf, [[1, 1], [0, 1]])
        self.assertEqual((len(R.powers), len(R.powers2)), (2, 3))
        rng = np.random.default_rng(36)
        A = random_matrix(rng, 3, 0.2)
        R = cora.dynamics.mat_exp.expm_independent_mixed(A, 3, 9)
        total = interval_matrix(R.enclosure + R.enclosure_rest)
        self.assertTrue(all(total.contains(exponential(member(A, rng)), tol=1e-12) for _ in range(20)))
        with self.assertRaises(cora.errors.WrongValue):
            cora.dynamics.mat_exp.expm_independent_mixed(A, 0, 3)
        with self.assertRaises(cora.errors.DimensionMismatch):
            cora.dynamics.mat_exp.expm_independent_mixed(interval_matrix(np.ones((1, 3))), 1, 3)


class Gradients(unittest.TestCase):
    """Autograd through the operations equals central differences (piecewise ones off their kinks)."""

    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")
        if not cora.has_torch:
            self.skipTest("needs a build with torch")

    def check(self, f, center, delta):
        import torch
        center = torch.tensor(center, dtype=torch.float64, requires_grad=True)
        delta = torch.tensor(delta, dtype=torch.float64, requires_grad=True)

        def result(c, d):
            R = f(interval_matrix(c, d))
            return R if isinstance(R, torch.Tensor) else torch.stack([R.inf, R.sup])

        self.assertTrue(torch.autograd.gradcheck(result, (center, delta), atol=1e-5, rtol=1e-4))

    def test_gradients(self):
        center, delta = [[1.0, 0.4], [0.3, 1.2]], [[0.2, 0.1], [0.05, 0.3]]
        self.check(lambda A: A.abs().sup, center, delta)
        self.check(lambda A: A.center, center, delta)
        self.check(lambda A: A.inf, center, delta)
        self.check(lambda A: A.infinity_norm(), center, delta)
        self.check(lambda A: A.norm("fro"), center, delta)
        self.check(lambda A: A.exact_square(), center, delta)
        # gradients of the matrix operations
        self.check(lambda A: A.matrix_power(3), center, delta)
        self.check(lambda A: A @ A, center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.dependent_terms(A, 0.5)[1], center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.expm(A, 6).enclosure, center, delta)
        self.check(lambda A: A + A, center, delta)
        self.check(lambda A: A + 1.5, center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.powers(A, 4)[3], center, delta)
        self.check(lambda A: A.half_width, center, delta)
        self.check(lambda A: A.sup, center, delta)
        self.check(lambda A: A.volume(), center, delta)
        self.check(lambda A: A.vertex_matrices()[0], center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.expm_norm_infinity(A, 0.5), center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.expm_absolute_bound(A, 0.5), center, delta)
        for style in (0, 1, 2):
            self.check(lambda A, style=style: cora.dynamics.mat_exp.expm_taylor_horner_scaling(A, 6, style),
                       center, delta)
        self.check(lambda A: cora.dynamics.mat_exp.expm_independent_mixed(A, 2, 6).enclosure, center, delta)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def interval_matrix(center, delta=None):
    """CORA's intervalMatrix: an Interval as it is, a point matrix, or the matrices center +- |delta|."""
    if isinstance(center, cora.sets.Interval):
        return center
    if delta is None:
        return cora.sets.Interval.matrix(center, center)
    return cora.sets.Interval.from_center_delta(center, delta)


# [[[1, 2], [-1, 1]], [[0, 3], [2, 2]]]
EXAMPLE = interval_matrix(cora.sets.Interval.matrix(np.array([[1.0, -1.0], [0.0, 2.0]]),
                                                   np.array([[2.0, 1.0], [3.0, 2.0]])))


def random_matrix(rng, n, spread):
    return interval_matrix(0.5 * rng.standard_normal((n, n)), rng.uniform(0, spread, (n, n)))


def member(A, rng):
    inf, sup = A.inf, A.sup
    return inf + (sup - inf) * rng.uniform(0, 1, inf.shape)


def exponential(M):
    """exp(M) by the Taylor series, enough terms for small matrices."""
    term, total = np.eye(len(M)), np.eye(len(M))
    for k in range(1, 40):
        term = term @ M / k
        total = total + term
    return total


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
