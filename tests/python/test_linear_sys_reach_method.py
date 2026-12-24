"""test_linear_sys_reach_method - the proven steps of alg.Standard and its option curvature"""

# Authors:       Claude Opus 5.6, Claude Sonnet 5.6
# Written:       22-December-2026
# Last update:   23-December-2026
# Reviewed:      ---

# CORA.cpp: coracpp/linearSys/reach_standard_sound

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.dynamics import LinearSys, alg
from cora.errors import WrongValue
from cora.sets import PolyZonotope, Zonotope


class Method(unittest.TestCase):
    def test_every_backend_takes_the_proven_steps(self):
        lean, eigen = reach("lean"), reach("eigen")
        self.assertTrue(lean.proven and eigen.proven)
        # the sums of eigen have another order: a few units in the last place per step
        self.assertTrue(same(lean, eigen, tol=1e-13))

    def test_the_curvature_of_the_proven_steps(self):
        # without an input the default bounds the curvature from the state
        sets = {c: reach("lean", curvature=c) for c in ("auto", "matrix", "speed")}
        self.assertTrue(same(sets["auto"], sets["matrix"]))
        self.assertFalse(same(sets["speed"], sets["matrix"]))
        self.assertIn("curvature='speed'", repr(alg.Standard(time_step=0.1, curvature="speed")))
        with self.assertRaisesRegex(WrongValue, "curvature must be 'auto', 'matrix' or 'speed'"):
            reach("lean", curvature="tight")

    def test_a_batch_and_a_polynomial_zonotope(self):
        with cora.backend("eigen"):
            sys = LinearSys(A)
            batch = Zonotope(np.zeros((2, 2)), np.ones((2, 1, 2)))
            R = sys.reach(batch, t_final=0.2, time_step=0.1)
            self.assertEqual((len(R.time_interval), R.proven), (2, True))
            poly = sys.reach(initial_set=PolyZonotope(start()), t_final=0.2, time_step=0.1)
            self.assertFalse(poly.proven)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

A = np.array([[-0.2, 1.0], [-1.0, -0.2]])


def start():
    return Zonotope(np.array([1.0, 0.5]), np.array([[0.1, 0.0], [0.0, 0.2]]))


def reach(backend, **options):
    """The sets of x' = A x on a backend."""
    with cora.backend(backend):
        return LinearSys(A).reach(start(), t_final=0.5, time_step=0.1, **options)


def same(a, b, tol=0.0):
    """Whether two runs have the same sets, bit for bit or within a tolerance."""
    pairs = list(zip(a.time_interval + a.time_point, b.time_interval + b.time_point, strict=True))
    return all(p.shape == q.shape and np.all(np.abs(np.asarray(p) - np.asarray(q)) <= tol)
               for x, y in pairs for p, q in ((x.center, y.center), (x.generators, y.generators)))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
