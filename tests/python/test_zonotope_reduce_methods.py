"""test_zonotope_reduce_methods - the order reductions of Zonotope by method, the exact norm,

orth_vectors and volume_ratio, in Python, on numpy and Eigen alone.
"""

# Authors:       Claude Sonnet 5.5
# Written:       16-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Anna Kopetzki, Niklas Kochdumper, Carlos Valero
# CORA: contSet/@zonotope/private/priv_reduceCombastel.m
# CORA: contSet/@zonotope/private/priv_reduceIdx.m
# CORA: contSet/@zonotope/private/priv_reduceMethA.m
# CORA: contSet/@zonotope/private/priv_reduceMethB.m
# CORA: contSet/@zonotope/private/priv_reduceMethC.m
# CORA: contSet/@zonotope/private/priv_reduceMethE.m
# CORA: contSet/@zonotope/private/priv_reduceMethF.m
# CORA: contSet/@zonotope/private/priv_reduceRedistribute.m
# CORA: contSet/@zonotope/private/priv_reduceCluster.m
# CORA: contSet/@zonotope/private/priv_reduceScott.m
# CORA: contSet/@zonotope/private/priv_reduceValero.m
# CORA: contSet/@zonotope/private/priv_reduceScale.m
# CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m
# CORA: contSet/@zonotope/private/priv_norm_exact.m
# CORA: contSet/@zonotope/orthVectors.m
# CORA: contSet/@zonotope/volumeRatio.m
# CORA: contSet/@zonotope/private/priv_encEllipsoid.m
# CORA: contSet/@zonotope/private/priv_inscEllipsoid.m
# CORA: contSet/@zonotope/private/priv_minSubZonotope.m
# CORA: contSet/@zonotope/private/priv_kmeansFilter.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def zonotope(c, G):
    return cora.sets.Zonotope(np.array(c, dtype=float), np.array(G, dtype=float))


def random_zonotope(rng, n, m):
    return zonotope(rng.standard_normal(n), rng.standard_normal((m, n)))


def holds(Z, R, rng):
    """Whether sampled points of Z lie in R and R's support function is at least Z's."""
    # sampled points of Z are in R
    points = Z.rand_point(50)
    ok = bool(np.all(R.contains(points, "exact", 1e-7)))
    # the support function in random directions
    for _ in range(10):
        d = rng.standard_normal(Z.center.shape[0])
        ok = ok and R.support_function(d) >= Z.support_function(d) - 1e-7
    return ok


# the methods that reduce by name
NAMES = ("girard", "pca", "combastel", "methA", "methB", "methC", "methF", "redistribute",
         "cluster", "scott", "valero", "scale")


class Reductions(unittest.TestCase):
    def setUp(self):
        # the Eigen backend with a fixed seed
        self.enterContext(cora.backend("eigen"))
        self.rng = np.random.default_rng(2026)

    def test_every_method_holds_the_zonotope(self):
        # orders 1 and 2 in 2 and 3 dimensions: the enclosure and the bound
        for n in (2, 3):
            for order in (1, 2):
                Z = random_zonotope(self.rng, n, n * order + 4)
                for name in NAMES:
                    R = Z.reduce(name, order)
                    self.assertTrue(holds(Z, R, self.rng), f"{name}, n = {n}, order {order}")
                    np.testing.assert_allclose(R.center, Z.center, atol=1e-12)
                    bound = n if name == "methF" else order * n
                    self.assertLessEqual(R.generators.shape[0], bound, name)

    def test_methods_by_name_are_the_methods(self):
        # the name calls the method, with and without the prefix
        Z = random_zonotope(self.rng, 3, 9)
        pairs = [("combastel", Z.reduce_combastel(2)), ("methA", Z.reduce_meth_a(2)),
                 ("methB", Z.reduce_meth_b(2)), ("methC", Z.reduce_meth_c(2)),
                 ("methF", Z.reduce_meth_f()), ("redistribute", Z.reduce_redistribute(2)),
                 ("cluster", Z.reduce_cluster(2)), ("scott", Z.reduce_scott(2)),
                 ("valero", Z.reduce_valero(2)), ("scale", Z.reduce_scale(2))]
        for name, R in pairs:
            np.testing.assert_allclose(Z.reduce(name, 2).generators, R.generators, err_msg=name)
        np.testing.assert_allclose(Z.reduce("approxdep_combastel", 2).generators,
                                   Z.reduce_combastel(2).generators)
        np.testing.assert_allclose(Z.reduce(2).generators, Z.reduce("girard", 2).generators)
        with self.assertRaises(cora.errors.WrongValue):
            Z.reduce("other")

    def test_by_hand(self):
        # Combastel, idx and the methods A, B, C on a hand case, and the refused option
        Z = zonotope([0, 0], [[3, 0], [0, 2], [0.1, 0.1], [0.2, -0.1], [0.05, 0]])
        np.testing.assert_allclose(Z.reduce_combastel(2).generators,
                                   [[3, 0], [0, 2], [0.35, 0], [0, 0.2]], atol=1e-12)
        W = zonotope([1, 1], [[1, -2], [3, 4], [5, 6]])
        np.testing.assert_allclose(W.reduce_idx([0, 2]).generators, [[3, 4], [6, 0], [0, 8]])
        with self.assertRaises(cora.errors.WrongValue):
            W.reduce_idx([3])
        axes = zonotope([0, 0], [[1, 0], [0, 1], [0.1, 0], [0, 0.1]])
        for R in (axes.reduce_meth_a(1), axes.reduce_meth_b(1, 3), axes.reduce_meth_c(1)):
            np.testing.assert_allclose(R.generators, [[1.1, 0], [0, 1.1]], atol=1e-12)
        with self.assertRaises(cora.errors.NotSupported):
            Z.reduce_cluster(1, 2)

    def test_parallelotopes_of_method_e(self):
        # three parallelotopes, each holding Z, the first of least volume
        Z = random_zonotope(self.rng, 3, 9)
        P = Z.reduce_meth_e(3)
        self.assertEqual(len(P), 3)
        for p in P:
            self.assertTrue(holds(Z, p, self.rng))
            self.assertEqual(p.generators.shape[0], 3)
        self.assertLessEqual(P[0].volume(), P[1].volume() * (1 + 1e-9))

    def test_hausdorff_bound(self):
        # the template within the distance bound in the axis directions
        Z = random_zonotope(self.rng, 3, 8)
        R, dH = Z.reduce_scale_hausdorff(1)
        self.assertTrue(holds(Z, R, self.rng))
        for i in range(3):
            for s in (1.0, -1.0):
                d = np.zeros(3)
                d[i] = s
                self.assertLessEqual(R.support_function(d), Z.support_function(d) + dH + 1e-7)


class NormOrthVolume(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_exact_norm(self):
        # the exact norm against all vertices, below the bound, the maximizer in Z
        G = [[2, -4], [5, -6], [4, 2], [3, 3]]
        Z = zonotope([0, 0], G)
        best = max(np.linalg.norm(np.array(G).T @ np.array(s))
                   for s in np.ndindex(2, 2, 2, 2) for s in [np.array(s) * 2 - 1])
        self.assertAlmostEqual(float(Z.norm(2, "exact")), best, places=10)
        self.assertLessEqual(float(Z.norm(2, "exact")), float(Z.norm(2, "ub")) + 1e-12)
        x = Z.norm_maximizer()
        self.assertTrue(bool(Z.contains(x, "exact", 1e-9)))
        with self.assertRaises(cora.errors.NotSupported):
            Z.norm(1, "exact")

    def test_orth_vectors(self):
        # orthonormal vectors beside the generators
        Z = zonotope([0, 0, 0], [[1, 2, 0], [0, 1, 1]])
        V = Z.orth_vectors()
        self.assertEqual(V.shape, (1, 3))
        np.testing.assert_allclose(Z.generators @ V.T, 0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(V, axis=1), 1, atol=1e-12)
        self.assertEqual(zonotope([0, 0], [[1, 0], [0, 1]]).orth_vectors().shape, (0, 2))

    def test_norm_based_ellipsoids(self):
        # the norm-based ellipsoids hold, respectively lie in, the zonotope
        rng = np.random.default_rng(5)
        Z = random_zonotope(rng, 2, 5)
        outer, inner = Z.ellipsoid("outer:norm"), Z.ellipsoid("inner:norm")
        self.assertTrue(bool(np.all(outer.contains(Z.rand_point(50, "extreme"), tol=1e-7))))
        self.assertTrue(bool(np.all(Z.contains(inner.rand_point(50, "extreme"), "exact", 1e-7))))
        # those of extreme volume are not worse
        self.assertLessEqual(Z.ellipsoid("outer:exact").volume(), outer.volume())
        self.assertGreaterEqual(Z.ellipsoid("inner:exact").volume(), inner.volume())

    def test_min_sub_zonotope(self):
        # a hand case, then every method to order 1
        Z = zonotope([1, 2], [[1, 0], [0, 1], [1, 1]])
        R, volume = Z.reduce_min_sub("minVolume")
        np.testing.assert_allclose(R.generators, [[0, 2], [2, 2]], atol=1e-12)
        self.assertAlmostEqual(volume, 16.0, places=9)
        R, volume = Z.reduce_min_sub("TSF")
        self.assertIsNone(volume)
        rng = np.random.default_rng(3)
        W = random_zonotope(rng, 3, 7)
        for name in ("minVolume", "VSF", "TSF", "shortestGenVol", "shortestGenTSF", "scalingDet"):
            R, _ = W.reduce_min_sub(name, 1.0)
            self.assertEqual(R.generators.shape[0], 3)
            self.assertTrue(holds(W, R, rng), name)
        with self.assertRaises(cora.errors.WrongValue):
            W.reduce_min_sub("other")

    def test_volume_ratio(self):
        # the ratio of boxes and the refused dims
        Z = zonotope([0, 0], [[1, 0], [0, 1]])
        box = cora.sets.Interval(np.array([-2.0, -2.0]), np.array([2.0, 2.0]))
        P = cora.sets.Polytope(box)
        self.assertAlmostEqual(Z.volume_ratio(P), 2.0, places=9)
        self.assertAlmostEqual(Z.volume_ratio(P, 1), 2.0, places=9)
        with self.assertRaises(cora.errors.WrongValue):
            Z.volume_ratio(P, 3)

    def test_an_own_reduction(self):
        Z = zonotope([0, 0], [[1, 0], [0, 1], [0.5, 0.5]])

        @cora.register(cora.sets.Zonotope.reduce, "py_box", guarantee="outer")
        def py_box(Z, order):
            """The box around Z."""
            return Z.interval().zonotope()

        np.testing.assert_allclose(np.abs(Z.reduce("py_box", 1).generators).sum(0), [1.5, 1.5])
        entry = cora.choices("Zonotope.reduce", "method")["py_box"]
        self.assertEqual(entry.description, "The box around Z.")
        self.assertIn("test_zonotope_reduce_methods.py", entry.source)
        self.assertIn("py_box", str(cora.choices("Zonotope.reduce", "method")))
        # the function itself in place of the name, with the same checks
        self.assertEqual(Z.reduce(lambda Z: Z.interval().zonotope(), 1).generators.shape, (2, 2))
        with self.assertRaisesRegex(ValueError, "generators"):
            Z.reduce(lambda Z: Z, 1)
        with self.assertRaisesRegex(ValueError, "guarantee"):
            cora.register(cora.sets.Zonotope.reduce, "py_wrong", guarantee="upper")(py_box)
        # what it returns is no zonotope, or it raises: the error names the cause
        cora.register(cora.sets.Zonotope.reduce, "py_none")(lambda Z, order: None)
        with self.assertRaisesRegex(ValueError, "has to return a Zonotope"):
            Z.reduce("py_none", 1)
        cora.register(cora.sets.Zonotope.reduce, "py_raise")(lambda Z, order: 1 / 0)
        with self.assertRaises(ZeroDivisionError):
            Z.reduce("py_raise", 1)
        # a built-in one is never replaced
        with self.assertRaisesRegex(ValueError, "girard"):
            cora.register(cora.sets.Zonotope.reduce, "girard", replace=True)(py_box)


if __name__ == "__main__":
    unittest.main()

# ---------------------------------------  END OF CODE  ---------------------------------------- #

# ----------------------------------------  END OF CODE  ----------------------------------------- #
