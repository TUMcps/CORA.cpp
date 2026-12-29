"""test_simple_rows - the smaller operations of the sets, the Taylor models and a location

Each call once from Python: holes and the quadratic map of polygons, the polynomial zonotope of a
capsule, fewer constraints, random and enclosing level sets, level sets and volumes of polynomial
zonotopes, Taylor models, the cut of reachable sets and the empty object of a polytope.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner
# CORA: contSet/@polygon/getHoles.m
# CORA: contSet/@polygon/quadMap.m
# CORA: contSet/@capsule/polyZonotope.m
# CORA: contSet/@conZonotope/reduceConstraints.m
# CORA: contSet/@levelSet/enclosePoints.m
# CORA: contSet/@levelSet/generateRandom.m
# CORA: contSet/@polyZonotope/levelSet.m
# CORA: contSet/@polyZonotope/volume_.m
# CORA: contSet/@taylm/display.m
# CORA: contSet/@taylm/generateRandom.m
# CORA: contSet/@taylm/vertices_.m
# CORA: matrixSet/@matPolytope/representsa.m
# CORA: contSet/@polytope/isemptyobject.m
# CORA: hybridDynamics/@location/potOut.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


def square(lo, hi):
    return cora.sets.Polygon(np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=float))


class SimpleRows(unittest.TestCase):
    # holes and the quadratic map of polygons
    def test_polygons(self):
        holes = square(0, 6).set_difference(square(2, 4)).get_holes()
        self.assertEqual(len(holes), 1)
        self.assertAlmostEqual(float(holes[0].volume()), 4.0)
        matrices = [np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])]
        self.assertGreater(square(1, 2).quad_map(matrices).num_pieces, 0)
        self.assertGreater(square(1, 2).quad_map(square(0, 1), matrices).num_pieces, 0)

    # conversions, constraints and volumes
    def test_sets(self):
        capsule = cora.sets.Capsule(np.array([1.0, 2.0]), np.array([2.0, 0.0]), 0.5)
        np.testing.assert_allclose(capsule.poly_zonotope().interval().sup, [3.5, 2.5])
        constrained = cora.sets.ConZonotope(
            np.zeros(2), np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([[1.0, 1.0, 1.0]]), np.array([1.0]))
        self.assertEqual(constrained.reduce_constraints(0).b.shape[0], 0)
        box = cora.sets.PolyZonotope(cora.sets.Zonotope(np.zeros(2), np.eye(2)))
        self.assertAlmostEqual(float(box.volume()), 4.0)
        self.assertTrue(bool(np.all(box.level_set(1).contains(np.zeros((1, 2))))))
        self.assertTrue(cora.sets.Polytope(np.zeros((0, 2)), np.zeros(0)).representsa("fullspace"))
        self.assertTrue(cora.sets.Polytope(np.zeros((0, 2)), np.zeros(0)).is_empty_object)
        self.assertFalse(cora.sets.Polytope(np.eye(2), np.ones(2)).is_empty_object)

    # level sets around points and random ones
    def test_level_sets(self):
        points = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        enclosure = cora.sets.LevelSet.enclose_points(points)
        self.assertTrue(bool(np.all(enclosure.contains(points, tol=1e-6))))
        random = cora.sets.LevelSet.generate_random(cora.Rng(3), n=3, nr_equations=2)
        self.assertEqual(random.num_equations, 2)

    # Taylor models: random ones, their display and their points
    def test_taylor_models(self):
        models = cora.sets.Taylm.generate_random(cora.Rng(1), 2)
        self.assertEqual(len(models), 2)
        self.assertIn("a1", str(models[0]))
        self.assertEqual(cora.sets.Taylm.vertices(models).shape[1], 2)

    # a matrix polytope and the cut of reachable sets
    def test_matrix_and_location(self):
        one = cora.sets.Polytope.matrix(np.array([[[1.0, 2.0], [0.0, 1.0]]]))
        self.assertTrue(one.stacked().representsa("point"))
        location = cora.dynamics.Location(
            "a", cora.sets.Polytope(np.array([[1.0]]), np.array([2.0])), [],
            cora.dynamics.LinearSys(np.zeros((1, 1)), np.eye(1)))
        sets = [cora.sets.Zonotope(np.array([2.0]), np.array([[1.0]])),
                cora.sets.Zonotope(np.array([3.5]), np.array([[0.5]]))]
        self.assertEqual(len(location.pot_out(sets, [[0, 1]])), 1)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
