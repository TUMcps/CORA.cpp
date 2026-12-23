"""test_polynomial_set_ports - the polygon, zonotope bundle, interval and polynomial zonotope ports

Polygon enclose_points, generate_random, hausdorff_distance, remove_collinear_points,
expand_boundaries and get_regions; ZonoBundle volume, convex_hull and con_poly_zono; Interval
grid_points and isnan; PolyZonotope hausdorff_distance; StlInterval of an interval.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner, Mark Wetzlinger, Matthias Althoff
# CORA: contSet/@polygon/enclosePoints.m
# CORA: contSet/@polygon/generateRandom.m
# CORA: contSet/@polygon/hausdorffDist.m
# CORA: contSet/@polygon/removeCollinearPoints.m
# CORA: contSet/@polygon/expandBoundaries.m
# CORA: contSet/@polygon/getRegions.m
# CORA: contSet/@zonoBundle/volume_.m
# CORA: contSet/@zonoBundle/convHull_.m
# CORA: contSet/@zonoBundle/conPolyZono.m
# CORA: contSet/@interval/gridPoints.m
# CORA: contSet/@interval/isnan.m
# CORA: contSet/@interval/stlInterval.m
# CORA: contSet/@polyZonotope/hausdorffDist.m
# CORA: contSet/@conPolyZono/enclose.m
# CORA: contSet/@conPolyZono/generateRandom.m
# CORA: contSet/@zonoBundle/encloseTight.m
# CORA: contSet/@polyZonotope/relaxExponents.m
# CORA: contSet/@polyZonotope/isPolytope.m
# CORA: contSet/@conPolyZono/reduceConstraints.m
# CORA: contSet/@conPolyZono/or.m
# CORA: contSet/@interval/dim.m
# CORA: contSet/@interval/display.m
# CORA: contSet/@interval/string.m
# CORA: contSet/@interval/jsonencode.m
# CORA: contSet/@conPolyZono/isFullDim.m
# CORA: contSet/@conPolyZono/isBounded.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class Polygons(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.square = cora.sets.Polygon(np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]]))

    def test_enclose_points_and_generate_random(self):
        # the hull of the corners and an inner point is the square
        points = np.array([[0.0, 0], [2, 0], [2, 2], [0, 2], [1, 1]])
        self.assertAlmostEqual(cora.sets.Polygon.enclose_points(points).volume(), 4.0)
        pgon = cora.sets.Polygon.generate_random(cora.Rng(1))
        self.assertEqual(pgon.num_pieces, 1)
        self.assertGreater(pgon.volume(), 0.0)

    def test_distances_and_regions(self):
        # the Hausdorff distance to a shifted copy and to points; two squares apart are two regions
        moved = self.square.plus(np.array([1.0, 0.0]))
        self.assertAlmostEqual(self.square.hausdorff_distance(moved), 1.0)
        self.assertAlmostEqual(self.square.hausdorff_distance(np.array([[0.5, 0.5], [2.0, 0.5]])), 1.0)
        apart = self.square.unite(self.square.plus(np.array([3.0, 0.0])))
        self.assertEqual(len(apart.get_regions()), 2)

    def test_collinear_points_and_expansion(self):
        # a square with the midpoints of its edges has four vertices without them
        eight = cora.sets.Polygon(
            np.array([[0.0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]])
        )
        self.assertEqual(eight.remove_collinear_points().vertices().shape[0], 4)
        # the square expanded by 1 holds the points within 1; shrinking is not available
        big = self.square.expand_boundaries(1.0)
        self.assertTrue(np.all(big.contains(np.array([1.9, 0.5]))))
        # shrinking needs the difference of non-convex regions
        with self.assertRaises(cora.errors.NotSupported):
            self.square.expand_boundaries(-1.0)


class Others(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_zono_bundle(self):
        # two copies of a square: the volume, the hull and the conversion
        square = cora.sets.Zonotope(np.zeros(2), np.eye(2))
        bundle = cora.sets.ZonoBundle([square, square])
        self.assertAlmostEqual(bundle.volume(), 4.0)
        self.assertAlmostEqual(bundle.convex_hull(bundle).volume(), 4.0, places=6)
        self.assertEqual(bundle.con_poly_zono().dim, 2)

    def test_interval_and_stl_interval(self):
        I = cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 1.0]))
        np.testing.assert_allclose(
            I.grid_points([3, 2]), [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
        )
        self.assertFalse(I.isnan())
        J = cora.specification.StlInterval(cora.sets.Interval(np.array([1.0]), np.array([2.0])))
        self.assertEqual((J.lower, J.upper), (1.0, 2.0))

    def test_dimension_and_text_of_an_interval(self):
        # the dimension, the text and the JSON of an interval
        I = cora.sets.Interval(np.array([0.0, 0.0]), np.array([2.0, 1.0]))
        self.assertEqual(I.dim, 2)
        self.assertIn("Interval", str(I))
        self.assertIn('"type":"Interval"', I.to_json())

    def test_con_poly_zono_dimension_and_boundedness(self):
        # a converted box is bounded; without independent generators is_full_dim proves nothing
        S = cora.sets.ZonoBundle([cora.sets.Zonotope(np.zeros(2), np.eye(2))]).con_poly_zono()
        self.assertTrue(S.is_bounded())
        self.assertFalse(S.is_full_dim())

    def test_con_poly_zono_enclose_and_generate_random(self):
        # the enclosure adds a factor; random sets have the requested counts
        G1, G2 = np.array([[1, 0.5], [0, 1.0]]), np.array([[0.3, -1], [2, 0.1]])
        E, A, b, EC = [[1, 0], [1, 2]], np.array([[1, -0.5]]), np.array([0.7]), [[1, 0], [0, 1]]
        P = cora.sets.ConPolyZono(np.array([1.0, 0]), G1, E, A, b, EC, np.zeros((0, 2)), [1, 2])
        Q = cora.sets.ConPolyZono(np.array([-2.0, 1]), G2, E, A, b, EC, np.zeros((0, 2)), [1, 2])
        ids = list(P.enclose(Q).id)
        # the new factor has a fresh identifier (a process-wide counter, not max(id) + 1)
        self.assertEqual(ids[:2], [1, 2])
        self.assertEqual(len(ids), 3)
        self.assertNotIn(ids[2], [1, 2])
        R = cora.sets.ConPolyZono.generate_random(cora.Rng(1), 3, 5, 2, 4, 2)
        self.assertEqual((np.shape(R.G)[1], np.shape(R.GI)[0]), (3, 2))

    def test_zono_bundle_enclose_tight(self):
        # one zonotope per frame and one around the principal axes
        square = cora.sets.Zonotope(np.zeros(2), np.eye(2))
        bundle = cora.sets.ZonoBundle([square, square])
        tight = bundle.enclose_tight(bundle, [np.eye(2)])
        self.assertEqual(len(tight.zonotopes), 2)

    def test_poly_zonotope_relax_exponents(self):
        # CORA's example: two merges, one shift of the center, the graph of the merges
        P = cora.sets.PolyZonotope(
            np.array([1.0, 2]),
            np.array([[1, 0], [2, 1], [-1, 3], [0.5, -2]]),
            np.array([[0.1, 0.2]]),
            np.array([[3, 1, 2, 4], [1, 1, 0, 0]]),
            [1, 2],
        )
        np.testing.assert_allclose(P.relax_exponents().c, [0.9375, 2.25])
        self.assertAlmostEqual(P.relax_exponents_graph()[0, 1], 0.384900179459751)

    def test_poly_zonotope_is_polytope(self):
        # CORA's examples have a product term: proven for neither
        E = np.array([[1, 0, 1], [0, 1, 1]])
        G1 = np.array([[1.5, -0.5], [-0.5, -2], [-0.5, 0.5]])
        G2 = np.array([[-0.5, 0.5], [-0.5, -2], [1.5, -0.5]])
        c = np.array([-0.5, 0.0])
        P1 = cora.sets.PolyZonotope(c, G1, np.zeros((0, 2)), E, [1, 2])
        P2 = cora.sets.PolyZonotope(c, G2, np.zeros((0, 2)), E, [1, 2])
        self.assertFalse(P1.is_polytope())
        self.assertFalse(P2.is_polytope())
        box = cora.sets.PolyZonotope(c, G1[:2], np.zeros((0, 2)), E[:, :2], [1, 2])
        self.assertTrue(box.is_polytope())

    def test_con_poly_zono_reduce_constraints(self):
        # the unit test of CORA: all constraints are removed by substitution
        S = cora.sets.ConPolyZono(
            np.zeros(2),
            np.array([[1.0, 0], [0, 1], [1, 1], [-1, 1]]),
            np.array([[1, 0, 1, 2], [0, 1, 1, 0], [0, 0, 1, 1]]),
            np.array([[1, -0.5, 0.5]]),
            np.array([0.5]),
            np.array([[0, 1, 2], [1, 0, 0], [0, 1, 0]]),
            np.zeros((0, 2)),
            [1, 2, 3],
        )
        R = S.reduce_constraints(0)
        np.testing.assert_allclose(R.c, [0.0, 0.5])
        self.assertEqual(np.shape(R.A)[0], 0)

    def test_con_poly_zono_unite(self):
        # the union with a zonotope adds two factors and the constraint block
        S = cora.sets.ConPolyZono(
            np.array([1.0, -1]),
            np.array([[0.5, 1], [1, -0.5]]),
            np.eye(2, dtype=int),
            np.array([[1.0, 1]]),
            np.array([0.3]),
            np.eye(2, dtype=int),
            np.zeros((0, 2)),
            [1, 2],
        )
        U = S.unite(cora.sets.Zonotope(np.array([2.0, 0]), np.eye(2)))
        np.testing.assert_allclose(U.c, [1.5, -0.5])
        self.assertEqual(len(U.id), 6)

    def test_poly_zonotope_hausdorff_distance(self):
        box = cora.sets.PolyZonotope(np.zeros(2), np.eye(2), np.zeros((0, 2)), [[1, 0], [0, 1]], [1, 2])
        self.assertAlmostEqual(box.hausdorff_distance(np.zeros((1, 2)), 0), np.sqrt(2.0))
        with self.assertRaises(cora.errors.DimensionMismatch):
            box.hausdorff_distance(np.zeros((1, 3)))


# ===========================================  MAIN  =========================================== #


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
