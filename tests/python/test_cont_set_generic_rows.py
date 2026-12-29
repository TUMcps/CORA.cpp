"""test_cont_set_generic_rows - the generic methods of contSet on several classes, in Python

volume, representsa, boundary_point, rand_point and vertices of sets of different classes through
the class of the set; the conversions into a class enclose the set; empty, origin and inf make what
they say; enclose_points, quad_map and cubic_map enclose the images of sampled points. Random sets
and points come from fixed seeds.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger, Niklas Kochdumper, Tobias Ladner
# CORA: contSet/@contSet/reorder.m
# CORA: contSet/@contSet/volume.m
# CORA: contSet/@contSet/volume_.m
# CORA: contSet/@contSet/representsa_.m
# CORA: contSet/@contSet/boundaryPoint.m
# CORA: contSet/@contSet/randPoint_.m
# CORA: contSet/@contSet/vertices_.m
# CORA: contSet/@contSet/capsule.m
# CORA: contSet/@contSet/conPolyZono.m
# CORA: contSet/@contSet/conZonotope.m
# CORA: contSet/@contSet/ellipsoid.m
# CORA: contSet/@contSet/polyZonotope.m
# CORA: contSet/@contSet/polygon.m
# CORA: contSet/@contSet/polytope.m
# CORA: contSet/@contSet/zonoBundle.m
# CORA: contSet/@contSet/zonotope.m
# CORA: contSet/@contSet/empty.m
# CORA: contSet/@contSet/origin.m
# CORA: contSet/@contSet/Inf.m
# CORA: contSet/@contSet/enclosePoints.m
# CORA: contSet/@contSet/quadMap.m
# CORA: contSet/@contSet/cubMap.m
# PROPERTY: contSet/@contSet/reorder.m
# PROPERTY: contSet/@contSet/volume.m
# PROPERTY: contSet/@contSet/volume_.m
# PROPERTY: contSet/@contSet/representsa_.m
# PROPERTY: contSet/@contSet/boundaryPoint.m
# PROPERTY: contSet/@contSet/randPoint_.m
# PROPERTY: contSet/@contSet/vertices_.m
# PROPERTY: contSet/@contSet/capsule.m
# PROPERTY: contSet/@contSet/conPolyZono.m
# PROPERTY: contSet/@contSet/conZonotope.m
# PROPERTY: contSet/@contSet/ellipsoid.m
# PROPERTY: contSet/@contSet/polyZonotope.m
# PROPERTY: contSet/@contSet/polygon.m
# PROPERTY: contSet/@contSet/polytope.m
# PROPERTY: contSet/@contSet/zonoBundle.m
# PROPERTY: contSet/@contSet/zonotope.m
# PROPERTY: contSet/@contSet/empty.m
# PROPERTY: contSet/@contSet/origin.m
# PROPERTY: contSet/@contSet/Inf.m
# PROPERTY: contSet/@contSet/enclosePoints.m
# PROPERTY: contSet/@contSet/quadMap.m
# PROPERTY: contSet/@contSet/cubMap.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.errors import Noops, WrongValue
from cora.sets import (
    Capsule,
    ConPolyZono,
    ContSet,
    ConZonotope,
    Ellipsoid,
    EmptySet,
    Fullspace,
    Interval,
    Polygon,
    Polytope,
    PolyZonotope,
    ZonoBundle,
    Zonotope,
)


# a zonotope of the plane with three generators that is not axis-aligned
def aux_zonotope():
    return Zonotope(np.array([1.0, -0.5]), np.array([[1.0, 0.4], [0.2, 0.7], [-0.3, 0.5]]))


# whether A has at least the support function of B in 20 directions
def aux_encloses(A, B, rng, tol=1e-9):
    for _ in range(20):
        d = rng.standard_normal(2)
        if float(np.squeeze(A.support_function(d))) < float(np.squeeze(B.support_function(d))) - tol:
            return False
    return True


# the generic methods on the classes
class GenericRows(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_reorder(self):
        # a commutative operation of two classes gives one result in either order
        rng = np.random.default_rng(6)
        for n in [1, 2, 3]:
            Z = Zonotope(rng.random(n), np.eye(n) * rng.random())
            box = Interval(-rng.random(n), np.ones(n))
            a, b = cora.sets.plus(Z, box), cora.sets.plus(box, Z)
            self.assertIsInstance(a, Zonotope)
            self.assertIsInstance(b, Zonotope)
            d = rng.standard_normal(n)
            self.assertAlmostEqual(float(np.squeeze(a.support_function(d))),
                                   float(np.squeeze(b.support_function(d))), places=12)
            self.assertEqual(cora.sets.is_intersecting(Z, box), cora.sets.is_intersecting(box, Z))

    def test_volume(self):
        box = Interval(np.array([0.0, -1.0, 2.0]), np.array([2.0, 1.0, 5.0]))
        for S in [box, Zonotope(box.center, np.diag(np.asarray(box.sup - box.inf) / 2)), Polytope(box)]:
            self.assertAlmostEqual(float(np.squeeze(ContSet.volume(S))), 12.0, places=8)
        # a random parallelogram has the area of its polytope
        rng = np.random.default_rng(4)
        for _ in range(5):
            Z = Zonotope(np.zeros(2), np.eye(2)).linear_map(1 + rng.random((2, 2)))
            self.assertAlmostEqual(float(np.squeeze(Z.volume())), float(Polytope(Z).volume()), places=7)
        # the empty set and the refused arguments
        self.assertEqual(float(np.squeeze(EmptySet(2).volume())), 0.0)
        with self.assertRaises(WrongValue):
            ContSet.volume(box, "approx")
        with self.assertRaises(WrongValue):
            ContSet.volume(box, "exact", 0)
        # an empty set has volume 0 even where the class has no volume
        self.assertEqual(float(np.squeeze(ContSet.volume(ConZonotope.empty(2)))), 0.0)
        with self.assertRaises(Noops):
            ContSet.volume(ConZonotope(aux_zonotope()))

    def test_representsa(self):
        # boxes of three classes represent the same kinds

        box = Interval(np.zeros(2), np.ones(2))
        for S in [box, Zonotope(box.center, np.diag(np.asarray(box.sup - box.inf) / 2)), Polytope(box)]:
            for kind in ["interval", "polytope"]:
                self.assertTrue(ContSet.representsa(S, kind))
            self.assertFalse(ContSet.representsa(S, "emptySet"))
            self.assertFalse(ContSet.representsa(S, "origin"))
        self.assertTrue(ContSet.representsa(EmptySet(3), "emptySet"))
        self.assertTrue(ContSet.representsa(Fullspace(3), "fullspace"))
        self.assertTrue(ContSet.representsa(Zonotope.origin(2), "origin"))

    def test_boundary_point(self):
        # the point on the ray lies in the set and a step beyond it does not
        rng = np.random.default_rng(4)
        box = Interval(np.array([-1.0, 0.0]), np.array([3.0, 2.0]))
        for S in [box, aux_zonotope()]:
            start = np.asarray(S.center)
            for _ in range(10):
                d = rng.standard_normal(2)
                # the point is in the set, a step beyond it is not, and it lies on the ray
                x = np.asarray(ContSet.boundary_point(S, d))
                self.assertTrue(np.all(S.contains(x, "exact", 1e-9)))
                self.assertFalse(np.all(S.contains(start + 1.01 * (x - start))))
                r = x - start
                self.assertLess(abs(r[0] * d[1] - r[1] * d[0]), 1e-8)
                self.assertGreater(r @ d, 0)
        # a zero direction, a start outside and a class without it are refused
        with self.assertRaises(WrongValue):
            ContSet.boundary_point(box, np.zeros(2))
        with self.assertRaises(WrongValue):
            ContSet.boundary_point(box, np.array([1.0, 0.0]), np.array([10.0, 10.0]))
        with self.assertRaises(Noops):
            ContSet.boundary_point(Polytope(box), np.array([1.0, 0.0]))

    def test_points_and_vertices(self):
        # sets of six classes in the plane
        rng = cora.Rng(4)
        Z = aux_zonotope()
        sets = [
            Z,
            Interval(np.array([0.0, -1.0]), np.array([2.0, 1.0])),
            Polytope(Z),
            Capsule(np.zeros(2), np.array([1.0, 0.0]), 0.5),
            Ellipsoid(np.array([[2.0, 0.5], [0.5, 1.0]])),
            ConZonotope(Z),
        ]
        # random points lie in the set, vertices are rows of the plane
        for S in sets:
            self.assertTrue(np.all(S.contains(S.rand_point(20, rng=rng), "exact", 1e-9)))
            self.assertEqual(np.asarray(S.vertices()).shape[1], 2)
        for S in sets[:3]:
            self.assertTrue(np.all(S.contains(S.vertices(), "exact", 1e-9)))

    def test_conversions(self):
        rng = np.random.default_rng(4)
        for _ in range(4):
            Z = aux_zonotope().linear_map(1 + rng.random((2, 2)))
            exact = [Polytope(Z), ConZonotope(Z), ZonoBundle(Z), Polygon(Z),
                     ConPolyZono(Z), PolyZonotope(Z)]  # fmt: skip
            for T in exact:
                d = rng.standard_normal(2)
                got, want = T.support_function(d), Z.support_function(d)
                self.assertAlmostEqual(float(np.squeeze(got)), float(np.squeeze(want)), places=7)
            self.assertTrue(aux_encloses(Capsule(Z), Z, rng))
            # an ellipsoid needs n independent generators
            Z2 = Zonotope(Z.center, 1 + rng.random((2, 2)))
            self.assertTrue(aux_encloses(Ellipsoid(Z2), Z2, rng))
            self.assertTrue(aux_encloses(Zonotope(Polytope(Z)), Z, rng, 1e-6))
            self.assertTrue(aux_encloses(Zonotope(ConZonotope(Z)), Z, rng, 1e-6))

    def test_empty_origin_inf(self):
        for n in [2, 3]:
            for cls in [Interval, Polytope, Capsule, ConZonotope, EmptySet]:
                self.assertTrue(cls.empty(n).representsa("emptySet"))
            for cls in [Interval, Polytope, Capsule, ConZonotope, Zonotope,
                        ZonoBundle, PolyZonotope, ConPolyZono]:  # fmt: skip
                O = cls.origin(n)
                if cls is not ZonoBundle:
                    self.assertTrue(O.representsa("point"))
                np.testing.assert_allclose(np.asarray(O.center), np.zeros(n), atol=1e-12)
            for S in [Interval.unbounded(n), Polytope.inf(n), Fullspace.inf(n)]:
                self.assertTrue(S.representsa("fullspace"))
                self.assertFalse(S.is_bounded())

    def test_enclose_points_and_maps(self):
        rng = cora.Rng(4)
        Z = aux_zonotope()
        points = np.asarray(Z.rand_point(25, rng=rng))
        for cls in [Interval, Polytope, Zonotope, Capsule, Ellipsoid]:
            self.assertTrue(np.all(cls.enclose_points(points).contains(points, "exact", 1e-6)))
        Zs = Zonotope(np.array([0.5, -0.2]), np.array([[0.3, 0.1], [0.0, 0.2], [0.1, -0.1]]))
        Q = [np.array([[1.0, 0.5], [-0.3, 2.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])]
        x = np.asarray(Zs.rand_point(30, rng=rng))
        images = np.stack([np.einsum("pi,ij,pj->p", x, q, x) for q in Q], axis=1)
        for S in [Zs, Zs.interval(), PolyZonotope(Zs), ConZonotope(Zs), ZonoBundle(Zs),
                  ConPolyZono(Zs)]:  # fmt: skip
            self.assertTrue(np.all(S.quad_map(Q).interval().contains(images, "exact", 1e-9)))
        T = [
            [np.array([[1.0, 0.0], [0.5, -1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])],
            [np.array([[0.5, 0.5], [0.0, 1.0]]), np.eye(2)],
        ]
        quad = [[np.einsum("pi,ij,pj->p", x, T[i][k], x) for k in range(2)] for i in range(2)]
        cubic = np.stack([sum(x[:, k] * quad[i][k] for k in range(2)) for i in range(2)], axis=1)
        for S in [Zs, ConZonotope(Zs), PolyZonotope(Zs)]:
            self.assertTrue(np.all(S.cubic_map(T).interval().contains(cubic, "exact", 1e-9)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
