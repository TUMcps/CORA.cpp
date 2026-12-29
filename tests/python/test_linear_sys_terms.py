"""test_linear_sys_terms - a linear system with all terms in Python

The offset c, the feedthrough D, the output offset k, the disturbance E w and the noise F v: the
constructor and the properties, the reach and output sets, the runs and the verdict, against the
solution of a scalar system by hand.
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger
# CORA: contDynamics/@contDynamics/contDynamics.m
# CORA: contDynamics/@linearSys/linearSys.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import cora.matlab
import numpy as np
from cora.dynamics import LinearSys
from cora.errors import NotSupported, WrongInputInConstructor
from cora.sets import Polytope, Zonotope
from cora.specification import Specification


def box(lo, hi):
    """The zonotope of the interval [lo, hi]."""
    return Zonotope(np.array([(lo + hi) / 2]), np.array([[(hi - lo) / 2]]))


class Terms(unittest.TestCase):
    # x' = -x + 1 + 3 w, y = x + 2 u + 5 + 4 v on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = LinearSys([[-1.0]], c=[1.0], D=[[2.0]], k=[5.0], E=[[3.0]], F=[[4.0]])
        self.T = 1 - np.exp(-1.0)

    # the properties, the printed code and the sizes
    def test_construction(self):
        s = self.sys
        self.assertEqual((s.dim, s.input_dim, s.disturbance_dim, s.noise_dim), (1, 1, 1, 1))
        self.assertIsNone(s.B)
        self.assertIsNone(s.C)
        np.testing.assert_array_equal(s.c, [1.0])
        np.testing.assert_array_equal(s.F, [[4.0]])
        self.assertEqual(eval(cora.print_code(s), {"LinearSys": LinearSys}), s)
        self.assertNotEqual(LinearSys([[-1.0]]), s)
        with self.assertRaises(WrongInputInConstructor):
            LinearSys([[-1.0]], c=[1.0, 2.0])

    # the reach set holds the disturbance, the output set the input and the noise
    def test_reach_and_output(self):
        p = {"input_set": box(-0.5, 0.5), "noise_set": box(0.0, 0.25)}
        R = self.sys.reach(box(0.0, 0.0), t_final=1.0, time_step=0.01, alg="standard",
                           disturbance_set=box(-1.0, 1.0), **p)
        X = R.time_point[-1].interval()
        np.testing.assert_allclose(X.supremum(), [4 * self.T], atol=0.05)
        Y = self.sys.output_set(R, **p).time_point[-1].interval()
        np.testing.assert_allclose(Y.supremum() - X.supremum(), [7.0], atol=1e-12)
        np.testing.assert_allclose(Y.infimum() - X.infimum(), [4.0], atol=1e-12)
        with self.assertRaises(NotSupported):
            self.sys.output_set(R)

    # one run under a constant input, disturbance and noise
    def test_simulate(self):
        T = self.sys.simulate(np.array([[0.0]]), t_final=1.0, input=np.array([1.0]),
                              with_output=True, disturbance=np.array([1.0]), noise=np.array([0.5]))
        np.testing.assert_allclose(np.asarray(T.y).ravel()[-1], 4 * self.T + 2 + 5 + 2, atol=1e-9)

    # the verdict flips at the largest output
    def test_verify(self):
        sys, top = LinearSys([[-1.0]], c=[1.0], k=[5.0]), 5 + self.T
        for bound, verified in ((top + 0.01, True), (top - 0.01, False)):
            spec = Specification.safe_set(Polytope(np.array([[1.0]]), np.array([bound])))
            res = sys.verify(box(0.0, 0.0), specs=[spec], input_set=box(0.0, 0.0), t_final=1.0)
            self.assertEqual(res.verified, verified)

    # the names of CORA
    def test_matlab(self):
        R = cora.matlab.linearSys([[-1.0]], c=[1.0], k=[5.0]).reach(box(0.0, 0.0), 0.1, 1.0)
        self.assertIsNotNone(R)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
