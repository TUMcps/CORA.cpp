"""test_linear_sys_falsify - LinearSys.falsify in Python: violations found by linear programs

The example of CORA's test: x' = A x + u with a rotating, stable A, the initial set [9.9, 10.1]^2 and
the input set [-1, 0]^2 on [0, 1]. An unsafe box around a reachable state is falsified, one far
away is not, and the run returned, simulated on its own, has the robustness of the optimum, which
no sampled run beats; a safe set that is too small is falsified; wrong calls raise.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper
# CORA: contDynamics/@linearSys/falsify.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np
from cora.errors import NotSupported, WrongValue
from cora.sets import Interval
from cora.specification import Specification


A = np.array([[-0.7, -2.0], [2.0, -0.7]])


# e^M by scaling and squaring of the Taylor series of order 20
def expm(M):
    squarings = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(axis=1).max(), 1e-300)))) + 1)
    X, term, E = M / 2**squarings, np.eye(len(M)), np.eye(len(M))
    for k in range(1, 21):
        term = term @ X / k
        E = E + term
    for _ in range(squarings):
        E = E @ E
    return E


# the state at t of x' = A x + u from x0 with the input u on the pieces that start at tu
def aux_flow(x0, tu, u, t):
    x = np.asarray(x0, dtype=float)
    for i in range(len(tu)):
        a, b = tu[i], min(tu[i + 1], t) if i + 1 < len(tu) else t
        if b > a:
            M = np.zeros((4, 4))
            M[:2, :2], M[:2, 2:] = A, np.eye(2)
            x = (expm(M * (b - a)) @ np.concatenate([x, u[i]]))[:2]
    return x


# the largest signed distance of the point to the rows of the box
def aux_robustness(x, lo, hi):
    return max(max(x - hi), max(lo - x))


class Falsify(unittest.TestCase):
    # every test runs on the Eigen backend
    def setUp(self):
        self.enterContext(cora.backend("eigen"))
        self.sys = cora.dynamics.LinearSys(A, np.eye(2))
        self.p = dict(
            initial_set=Interval(np.array([9.9, 9.9]), np.array([10.1, 10.1])),
            input_set=Interval(np.array([-1.0, -1.0]), np.array([0.0, 0.0])),
            t_final=1.0,
            n_const_inp=4,
        )

    # a box around a reachable state is hit, a far box is not
    def test_unsafe_boxes(self):
        y = aux_flow([10.0, 10.0], [0.0], [np.array([-0.5, -0.5])], 1.0)
        around = Specification.unsafe_set(Interval(y - 0.3, y + 0.3)).with_time(1.0, 1.0)
        r = self.sys.falsify([around], **self.p)
        self.assertTrue(r.falsified and r.robustness < 0)
        end = aux_flow(r.run.x0, r.run.tu, r.run.u, 1.0)
        self.assertAlmostEqual(aux_robustness(end, y - 0.3, y + 0.3), r.robustness, places=6)
        lo, hi = np.array([100.0, 100.0]), np.array([101.0, 101.0])
        far = Specification.unsafe_set(Interval(lo, hi)).with_time(1.0, 1.0)
        s = self.sys.falsify([far], **self.p)
        self.assertFalse(s.falsified)
        self.assertGreater(s.robustness, 0)
        # no sampled run is below the optimum, and the run attains it
        rng = np.random.default_rng(4)
        tu = np.arange(4) / 4
        for _ in range(100):
            x0, w = rng.uniform(9.9, 10.1, 2), rng.uniform(-1.0, 0.0, (4, 2))
            self.assertGreaterEqual(aux_robustness(aux_flow(x0, tu, w, 1.0), lo, hi), s.robustness - 1e-6)
        end = aux_flow(s.run.x0, s.run.tu, s.run.u, 1.0)
        self.assertAlmostEqual(aux_robustness(end, lo, hi), s.robustness, places=6)

    # a safe set that holds everything is not left, a small one is
    def test_safe_boxes(self):
        big = Interval(np.array([-50.0, -50.0]), np.array([50.0, 50.0]))
        self.assertFalse(self.sys.falsify([Specification.safe_set(big)], **self.p).falsified)
        small = Interval(np.array([-0.1, -0.1]), np.array([0.1, 0.1]))
        self.assertTrue(self.sys.falsify([Specification.safe_set(small)], **self.p).falsified)

    # wrong calls raise
    def test_refusals(self):
        spec = Specification.unsafe_set(Interval(np.array([0.0, 0.0]), np.array([1.0, 1.0])))
        with self.assertRaises(WrongValue):
            self.sys.falsify([spec], initial_set=self.p["initial_set"], t_final=0.0)
        with self.assertRaises(NotSupported):
            self.sys.falsify([spec], algorithm="multi_opt", **self.p)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
