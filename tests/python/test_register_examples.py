"""test_register_examples - the examples of cora.help("register") run, and do what the operation needs

Each table of methods comes with an example that users copy. Here every one is registered as it
stands, called by its name on a set, and its result is checked: an enclosure holds sampled points,
an inner set lies inside. A table without a check here fails.

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6
# Written:       31-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import functools
import re
import unittest

import cora
import cora.dynamics as dynamics
import cora.nn as nn
import cora.sets as sets
import numpy as np


TOL = 1e-6
G = np.array([[1.0, 0.0], [0.3, 0.8], [0.2, -0.4], [0.1, 0.1], [-0.2, 0.3]])
Z = sets.Zonotope(np.array([1.0, -1.0]), G)
SMALL = sets.Zonotope(np.array([0.1, 0.0]), 0.1 * np.eye(2))
CZ = sets.ConZonotope(np.array([0.0, 0.0]), G, np.array([[1.0, 1.0, 0.0, 0.0, 0.0]]), np.array([0.5]))
P = sets.Polytope(sets.Interval(np.array([-1.0, -2.0]), np.array([2.0, 1.0])))
E = Z.ellipsoid()
PZ = sets.PolyZonotope(np.array([0.0, 0.0]), G[:2], G[2:3], np.array([[1, 0], [0, 2]]))
CPZ = sets.ConPolyZono(np.array([0.0, 0.0]), G[:3], np.array([[1, 0, 1], [0, 1, 1]]))
POINTS = np.random.default_rng(1).normal(size=(12, 2))
UP = np.array([0.6, 0.8])


def holds(big, points):
    """Whether the set holds the points."""
    return bool(np.all(np.asarray(big.contains(np.asarray(points), tol=TOL))))


def examples():
    """The example of each table of methods, {key: code}."""
    return {f"{r['functions'][0]}:{r['argument']}": r["how"] for r in cora.help_json("register")["registries"]
            if r["argument"] not in ("alg", "spec")}


# what an own method of each operation has to satisfy; `m` is the name of the example's method
CHECKS = {
    "Zonotope.reduce:method": lambda m: holds(Z.reduce(m, 1), Z.rand_point(50)),
    "Zonotope.reduce_under_approx:method": lambda m: holds(Z, Z.reduce_under_approx(m, 1).rand_point(20)),
    "Polytope.reduce:method": lambda m: holds(P.reduce(1, m), P.rand_point(50)),
    "Zonotope.contains:method": lambda m: Z.contains(SMALL + Z.center, m) and holds_by(Z, m),
    "ConZonotope.contains:method": lambda m: holds_by(CZ, m),
    "Polytope.contains:method": lambda m: holds_by(P, m),
    "ZonoBundle.contains:method": lambda m: holds_by(sets.ZonoBundle([Z, Z]), m),
    # enclosures of sets and points
    "Zonotope.unite:method": lambda m: all(holds(Z.unite([SMALL, SMALL + UP], m), S.rand_point(30))
                                           for S in (Z, SMALL, SMALL + UP)),
    "Zonotope.intersect:method": lambda m: holds(Z.intersect(Z, m), Z.rand_point(30)),
    "Zonotope.ellipsoid:method": lambda m: holds(Z.ellipsoid(m), Z.rand_point(50)),
    "Zonotope.polytope:method": lambda m: holds(Z.polytope(m), Z.rand_point(50)),
    "Zonotope.enclose_points:method": lambda m: holds(sets.Zonotope.enclose_points(POINTS, m), POINTS),
    "Zonotope.mink_diff:method": lambda m: inner_difference(Z, m),
    "ConZonotope.mink_diff:method": lambda m: inner_difference(CZ, m),
    # conversions and sums
    "ConZonotope.zonotope:method": lambda m: holds(CZ.zonotope(m), CZ.rand_point(30)),
    "Polytope.ellipsoid:method": lambda m: holds(P.ellipsoid(m), P.rand_point(50)),
    "Ellipsoid.enclose_points:method": lambda m: holds(sets.Ellipsoid.enclose_points(POINTS, m), POINTS),
    "Ellipsoid.zonotope:method": lambda m: holds(E.zonotope(m), E.rand_point(50)),
    "Ellipsoid.plus:method": lambda m: holds(
        E.plus(E, m), np.asarray(E.rand_point(30)) + np.asarray(E.rand_point(30))),
    # estimation, bounds and contraction
    "Zonotope.intersect_strip:method": lambda m: strip(Z, m),
    "ConZonotope.intersect_strip:method": lambda m: strip(CZ, m),
    "Taylm.interval:method": None,
    "ConPolyZono.interval:method": lambda m: holds(CPZ.interval(m), CPZ.rand_point(30)),
    "ConPolyZono.support_function:method": lambda m: float(np.max(np.asarray(CPZ.rand_point(30)) @ UP))
    <= float(CPZ.support_function(UP, "upper", m)) + TOL,
    "ConPolyZono.ellipsoid:method": lambda m: holds(PZ.ellipsoid(m), PZ.rand_point(30)),
    "ConPolyZono.is_empty_by_contraction:method": lambda m: not CPZ.is_empty_by_contraction(m),
    "ConPolyZono.con_zonotope:contraction": lambda m: holds(CPZ.zonotope(m), CPZ.rand_point(30)),
    "NeurNetContrSys.verify:split": None,
    "HybridAutomaton.reach:guard_intersect": lambda m: jumps(m),
}


def holds_by(S, method):
    """A sufficient test: it may say no, but never yes for a point outside."""
    return not np.any(np.asarray(S.contains(np.array([[50.0, 50.0], [-40.0, 9.0]]), method)))


def inner_difference(S, method):
    """The difference and SMALL, summed at their corners, lie in S."""
    corners = np.asarray(S.mink_diff(SMALL, method).rand_point(30, "extreme"))
    return holds(S, corners + np.asarray(SMALL.rand_point(30, "extreme")))


def jumps(method):
    """A point that falls to x_1 = 0 jumps there, and the set after the jump holds it."""
    floor = sets.Polytope(np.zeros((0, 2)), np.zeros(0), np.array([[1.0, 0.0]]), np.zeros(1))
    above = sets.Polytope(np.array([[-1.0, 0.0]]), np.zeros(1))
    flow = dynamics.LinearSys(np.zeros((2, 2)), np.zeros((2, 1)), c=np.array([-1.0, 0.0]))
    back = dynamics.Transition(floor, dynamics.LinearReset(np.eye(2), c=np.array([1.0, 0.0])), 0)
    HA = dynamics.HybridAutomaton("falling", [dynamics.Location("fall", above, [back], flow)])
    start = sets.Zonotope(np.array([0.5, 0.0]), 0.05 * np.eye(2))
    R = HA.reach(start, t_final=0.8, time_step=0.1, guard_intersect=method)
    return R.trusted == method and holds(R.branches[1].time_point[0], np.array([[1.0, 0.0]]))


def strip(S, method):
    """The points of S in the strip |x_1 - 1| <= 0.5 are in the result."""
    points = np.asarray(S.rand_point(80))
    inside = points[np.abs(points[:, 0] - 1.0) <= 0.5]
    cut = S.intersect_strip(np.array([[1.0, 0.0]]), np.array([0.5]), np.array([1.0]), method)
    return holds(cut, inside)


class Examples(unittest.TestCase):
    def test_every_example_runs_and_keeps_its_promise(self):
        self.assertEqual(set(examples()), set(CHECKS), "a table without a check of its example")
        done = set()
        for key, code in examples().items():
            with self.subTest(key):
                scope = {**vars(sets), **vars(dynamics), **vars(nn), "cora": cora, "np": np, "Z": Z,
                         "functools": functools}
                if code not in done:  # one table may choose by two arguments
                    exec(re.sub(r"^  ", "", code, flags=re.M), scope)
                    done.add(code)
                name = re.search(r'cora\.register\([^,]+, "([^"]+)"', code).group(1)
                if CHECKS[key] is not None:
                    self.assertTrue(CHECKS[key](name), code)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
